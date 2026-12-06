"""E-Waste Vision AI — Streamlit Application Entry Point."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from config.settings import Settings, get_settings
from src.ewaste_vision.analytics import (
    build_category_chart,
    build_confidence_histogram,
    build_history_trend_chart,
    build_source_chart,
    compute_detection_summary,
    compute_model_comparison,
)
from src.ewaste_vision.database import HistoryRepository
from src.ewaste_vision.detection import ModelLoadError, PipelineConfig, load_yolo_model
from src.ewaste_vision.recommendations import (
    EWASTE_DATABASE,
    generate_batch_recommendations,
    search_ewaste_database,
)
from src.ewaste_vision.reporting import build_report_dataframe, create_pdf_report
from src.ewaste_vision.services import DetectionService
from src.ewaste_vision.utils import image_to_bytes

st.set_page_config(
    page_title="E-Waste Vision AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #f8fafc; }
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .metric-label { font-size: 0.82rem; color: #475569; margin-bottom: 4px; }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #0f172a; }
    .status-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_cached_yolo_model(model_path: str) -> tuple[Any | None, str | None]:
    """Load and cache the YOLO11n model once per server process."""
    try:
        return load_yolo_model(model_path), None
    except ModelLoadError as exc:
        return None, str(exc)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "last_detections": [],
        "last_yolo_raw": [],
        "last_roboflow_raw": [],
        "last_warnings": [],
        "last_stage_counts": {},
        "last_original_bytes": None,
        "last_annotated_bytes": None,
        "last_filename": "",
        "batch_results": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_sidebar(
    settings: Settings,
    yolo_model: Any | None,
    yolo_error: str | None,
    repo: HistoryRepository,
) -> tuple[str, PipelineConfig, bool]:
    with st.sidebar:
        st.title("♻️ E-Waste Vision AI")
        st.caption(f"Version {settings.app_version}")

        nav = st.radio(
            "Navigation",
            [
                "🏠 Overview",
                "🔍 AI Detection",
                "📦 Batch Processing",
                "📊 Analytics Dashboard",
                "📚 Knowledge Center",
                "💡 Smart Recommendations",
                "🕒 Detection History",
                "📄 Report Center",
                "ℹ️ About Project",
            ],
        )

        st.divider()
        st.subheader("⚙️ Detection Settings")
        enable_yolo = st.checkbox("Enable YOLO11n", value=True)
        enable_yolo_tiled = st.checkbox("Enable YOLO Tiled Scan", value=True, disabled=not enable_yolo)
        enable_roboflow = st.checkbox("Enable Roboflow Model", value=True)
        enable_rf_adaptive = st.checkbox(
            "Enable Roboflow Adaptive Scan", value=True, disabled=not enable_roboflow
        )
        conf_thresh = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.90,
            value=float(settings.confidence_threshold),
            step=0.05,
        )
        iou_thresh = st.slider(
            "IoU Merge Threshold",
            min_value=0.10,
            max_value=0.85,
            value=float(settings.iou_threshold),
            step=0.05,
        )
        yolo_imgsz = st.select_slider("YOLO Image Size", options=[320, 480, 640, 800, 960], value=640)
        tile_size = st.select_slider("Tile Size (px)", options=[320, 480, 640, 800], value=640)
        tile_overlap = st.slider("Tile Overlap", min_value=0.0, max_value=0.50, value=0.20, step=0.05)
        retain_images = st.checkbox(
            "Retain Annotated Images on Disk", value=settings.retain_uploaded_images
        )

        st.divider()
        st.subheader("🩺 Pipeline Health")
        if yolo_model is not None:
            st.success("YOLO11n: Loaded")
        else:
            st.error("YOLO11n: Unavailable")
            if yolo_error:
                st.caption(yolo_error)

        if settings.roboflow_api_key:
            st.success("Roboflow API Key: Configured")
        else:
            st.warning("Roboflow API Key: Not Configured")

        try:
            agg = repo.get_aggregate_stats()
            st.success(f"SQLite DB: Ready ({agg['total_sessions']} sessions)")
        except Exception as exc:
            st.error(f"SQLite DB: Error ({exc})")

    config = PipelineConfig(
        enable_yolo=enable_yolo,
        enable_yolo_tiled=enable_yolo_tiled,
        enable_roboflow=enable_roboflow,
        enable_roboflow_adaptive=enable_rf_adaptive,
        yolo_confidence=min(conf_thresh, settings.yolo_confidence_threshold),
        roboflow_confidence=conf_thresh,
        final_confidence=conf_thresh,
        iou_threshold=iou_thresh,
        yolo_imgsz=yolo_imgsz,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        roboflow_model_id=settings.roboflow_model_id,
        roboflow_timeout=settings.roboflow_timeout,
    )
    return nav, config, retain_images


def _render_overview(settings: Settings, repo: HistoryRepository) -> None:
    st.title("♻️ E-Waste Vision AI")
    st.markdown(
        "Dual-model computer vision platform for **electronic waste detection**, "
        "**multi-model verification**, **structured recycling guidance**, and **audit-ready reporting**."
    )

    stats = repo.get_aggregate_stats()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Processed Images (History)", stats["total_sessions"])
    col2.metric("Total Detected Objects", stats["total_objects"])
    col3.metric("Cataloged Device Types", len(EWASTE_DATABASE))
    col4.metric("Detection Models", "YOLO11n + Roboflow")

    st.subheader("Pipeline Architecture")
    st.code(
        "Input Image -> Validation -> YOLO11n (Full + Tiled) + Roboflow (Full + Adaptive)\n"
        "-> Coordinate Normalization -> Class-Aware IoU Merge -> Multi-Model Verification\n"
        "-> E-Waste Classification -> Recommendations, Analytics, SQLite History & Reports",
        language="text",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Core Capabilities")
        st.markdown(
            "- **Coarse-to-Fine Scanning:** Combines full-image and tiled inference for dense scenes.\n"
            "- **Transparent Verification:** Preserves original confidence scores and tracks model agreement.\n"
            "- **Unknown Object Handling:** Flags unmapped detections for manual verification.\n"
            "- **SQLite History & Reports:** Stores session metadata and exports CSV/PDF reports."
        )
    with c2:
        st.subheader("Quick Start")
        st.markdown(
            f"1. Configure `ROBOFLOW_API_KEY` in `.env` (model: `{settings.roboflow_model_id}`).\n"
            "2. Open **🔍 AI Detection** to analyze a single image or camera frame.\n"
            "3. Use **📦 Batch Processing** for multiple images at once.\n"
            "4. Export results from **📄 Report Center**."
        )


def _render_detection(
    service: DetectionService,
    yolo_model: Any | None,
    config: PipelineConfig,
    retain_images: bool,
) -> None:
    st.header("🔍 AI Detection")
    input_mode = st.radio("Input Source", ["Upload Image", "Live Camera (Optional)"], horizontal=True)

    uploaded = None
    if input_mode == "Upload Image":
        uploaded = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG, WEBP, BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
    else:
        uploaded = st.camera_input("Capture image from webcam")

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        filename = getattr(uploaded, "name", "camera_capture.jpg")
        col_prev, col_act = st.columns([2, 1])
        with col_prev:
            st.image(raw_bytes, caption=f"Input: {filename}", use_container_width=True)
        with col_act:
            st.info(f"File size: {len(raw_bytes) / 1024:.1f} KB")
            run_clicked = st.button("🚀 Run Detection", type="primary", use_container_width=True)

        if run_clicked:
            with st.spinner("Running multi-path detection pipeline..."):
                resp = service.process_image_bytes(
                    image_bytes=raw_bytes,
                    filename=filename,
                    yolo_model=yolo_model,
                    pipeline_config=config,
                    save_to_history=True,
                    retain_image=retain_images,
                )
            if resp.error_message:
                st.error(resp.error_message)
            else:
                st.session_state["last_detections"] = resp.pipeline_result.detections
                st.session_state["last_yolo_raw"] = resp.pipeline_result.yolo_raw
                st.session_state["last_roboflow_raw"] = resp.pipeline_result.roboflow_raw
                st.session_state["last_warnings"] = resp.pipeline_result.warnings
                st.session_state["last_stage_counts"] = resp.pipeline_result.stage_counts
                st.session_state["last_original_bytes"] = raw_bytes
                st.session_state["last_annotated_bytes"] = (
                    image_to_bytes(resp.annotated_image) if resp.annotated_image else None
                )
                st.session_state["last_filename"] = filename
                st.success(
                    f"Detection complete (Session ID: `{resp.session_id}`). "
                    f"Found {len(resp.pipeline_result.detections)} object(s)."
                )

    for warn in st.session_state["last_warnings"]:
        st.warning(warn)

    detections = st.session_state["last_detections"]
    if st.session_state["last_annotated_bytes"]:
        st.subheader("Visual Comparison")
        c1, c2 = st.columns(2)
        with c1:
            st.image(st.session_state["last_original_bytes"], caption="Original", use_container_width=True)
        with c2:
            st.image(st.session_state["last_annotated_bytes"], caption="Annotated", use_container_width=True)
            st.download_button(
                "⬇️ Download Annotated Image",
                data=st.session_state["last_annotated_bytes"],
                file_name=f"annotated_{st.session_state['last_filename'] or 'output.png'}",
                mime="image/png",
            )

    if detections:
        st.subheader("Detection Results")
        df = build_report_dataframe(detections)
        st.dataframe(df, use_container_width=True, hide_index=True)

        with st.expander("🔬 Model Comparison (YOLO11n vs Roboflow)", expanded=False):
            comp = compute_model_comparison(
                st.session_state["last_yolo_raw"],
                st.session_state["last_roboflow_raw"],
                iou_threshold=config.iou_threshold,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("YOLO11n Raw", comp["yolo_count"])
            m2.metric("Roboflow Raw", comp["roboflow_count"])
            m3.metric("Shared Overlap", comp["shared_count"])
            m4.metric("YOLO / RF Only", f"{comp['yolo_only_count']} / {comp['roboflow_only_count']}")
            if comp["matched_pairs"]:
                st.dataframe(pd.DataFrame(comp["matched_pairs"]), use_container_width=True, hide_index=True)
            st.caption(
                "Note: Model agreement records spatial/class overlap between detectors; it is not a "
                "ground-truth accuracy metric."
            )


def _render_batch(
    service: DetectionService,
    yolo_model: Any | None,
    config: PipelineConfig,
    retain_images: bool,
) -> None:
    st.header("📦 Batch Processing")
    files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
    )
    if files and st.button("⚡ Process Batch", type="primary"):
        progress = st.progress(0)
        batch_rows: list[dict[str, Any]] = []
        all_detections: list[dict[str, Any]] = []
        failed_count = 0

        for idx, file in enumerate(files):
            resp = service.process_image_bytes(
                image_bytes=file.getvalue(),
                filename=file.name,
                yolo_model=yolo_model,
                pipeline_config=config,
                save_to_history=True,
                retain_image=retain_images,
            )
            if resp.error_message:
                failed_count += 1
                batch_rows.append(
                    {
                        "Filename": file.name,
                        "Status": "Failed",
                        "Objects": 0,
                        "Details": resp.error_message,
                    }
                )
            else:
                dets = resp.pipeline_result.detections
                all_detections.extend(dets)
                batch_rows.append(
                    {
                        "Filename": file.name,
                        "Status": "Success",
                        "Objects": len(dets),
                        "Details": f"Session {resp.session_id}",
                    }
                )
            progress.progress((idx + 1) / len(files))

        st.session_state["batch_results"] = {
            "summary_rows": batch_rows,
            "all_detections": all_detections,
            "failed_count": failed_count,
        }

    batch = st.session_state.get("batch_results")
    if batch:
        c1, c2, c3 = st.columns(3)
        c1.metric("Images Processed", len(batch["summary_rows"]))
        c2.metric("Total Detected Objects", len(batch["all_detections"]))
        c3.metric("Failed Images", batch["failed_count"])
        st.dataframe(pd.DataFrame(batch["summary_rows"]), use_container_width=True, hide_index=True)

        if batch["all_detections"]:
            batch_df = build_report_dataframe(batch["all_detections"])
            st.download_button(
                "⬇️ Download Batch CSV Report",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="ewaste_batch_report.csv",
                mime="text/csv",
            )


def _render_analytics(detections: list[dict[str, Any]], repo: HistoryRepository) -> None:
    st.header("📊 Analytics Dashboard")
    sessions = repo.list_sessions(limit=50)
    if not detections and not sessions:
        st.info("Run detection on an image first to populate analytics.")
        return

    if detections:
        summary = compute_detection_summary(detections)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Objects", summary["total_objects"])
        c2.metric("Unique Categories", summary["unique_categories"])
        c3.metric("High Confidence (>=60%)", summary["high_confidence_count"])
        c4.metric("Low Confidence (<35%)", summary["low_confidence_count"])
        c5.metric("Multi-Model Agreed", summary["multi_model_agreement_count"])

        st.subheader("Transparent Environmental & Safety Insights")
        i1, i2, i3 = st.columns(3)
        i1.metric("Electronic Items Detected", summary["total_objects"] - summary["unknown_object_count"])
        i2.metric("Battery-Containing Devices", summary["battery_device_count"])
        i3.metric("Storage / Data-Bearing Devices", summary["storage_device_count"])

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(build_category_chart(summary["category_counts"]), use_container_width=True)
        with col_b:
            st.plotly_chart(build_confidence_histogram(detections), use_container_width=True)

        st.plotly_chart(build_source_chart(summary["source_counts"]), use_container_width=True)
    else:
        st.info("No active image detections in this session; showing stored historical trends below.")

    if sessions:
        st.subheader("Historical Detection Trends")
        st.plotly_chart(build_history_trend_chart(sessions), use_container_width=True)


def _render_knowledge_center() -> None:
    st.header("📚 E-Waste Knowledge Center")
    categories = ["All"] + sorted({v["category"] for v in EWASTE_DATABASE.values()})
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Search devices, materials, or guidance")
    category = c2.selectbox("Filter by Category", categories)

    entries = search_ewaste_database(query=query, category=category)
    st.caption(f"Showing {len(entries)} device profile(s)")
    for entry in entries:
        with st.expander(f"{entry['device']} — {entry['category']}"):
            st.markdown(f"**Common Materials:** {entry['materials']}")
            st.markdown(f"**Handling Concern:** {entry['handling_concern']}")
            st.markdown(f"**Reuse Guidance:** {entry['reuse_guidance']}")
            st.markdown(f"**Recommended Action:** {entry['recommended_action']}")
            st.markdown(f"**Disposal Guidance:** {entry['disposal_guidance']}")


def _render_recommendations(detections: list[dict[str, Any]]) -> None:
    st.header("💡 Smart Recommendations")
    if not detections:
        st.info("Run detection on an image first to generate item-level recommendations.")
        return

    st.warning(
        "Recommendations are preliminary and based on visual class detection only. "
        "Physical inspection is required to assess actual device condition."
    )
    recs = generate_batch_recommendations(detections)
    for rec in recs:
        with st.expander(f"#{rec['object_id']} {rec['device']} ({rec['category']})", expanded=True):
            st.markdown(f"- **Reuse:** {rec['reuse_recommendation']}")
            st.markdown(f"- **Repair:** {rec['repair_recommendation']}")
            st.markdown(f"- **Recycling:** {rec['recycling_recommendation']}")
            st.markdown(f"- **Disposal:** {rec['disposal_guidance']}")
            for w in rec["safety_warnings"]:
                st.warning(w)


def _render_history(repo: HistoryRepository) -> None:
    st.header("🕒 Detection History")
    categories = ["All"] + sorted({v["category"] for v in EWASTE_DATABASE.values()}) + [
        "Unknown / Unsupported"
    ]
    c1, c2 = st.columns([2, 1])
    search = c1.text_input("Search by filename or session ID")
    cat = c2.selectbox("Filter by Category", categories)

    sessions = repo.list_sessions(search_query=search, category_filter=cat)
    if not sessions:
        st.info("No stored detection sessions match your filter.")
        return

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Session ID": s["session_id"],
                    "Timestamp": s["created_at"],
                    "Filename": s["image_filename"],
                    "Objects": s["object_count"],
                    "Categories": ", ".join(s["categories"]),
                }
                for s in sessions
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    selected_id = st.selectbox("Inspect Session", [s["session_id"] for s in sessions])
    if selected_id:
        details = repo.get_session_details(selected_id)
        if details and details["detections"]:
            st.dataframe(pd.DataFrame(details["detections"]), use_container_width=True, hide_index=True)
        if st.button("🗑️ Delete Selected Session"):
            repo.delete_session(selected_id)
            st.success(f"Deleted session `{selected_id}`.")
            st.rerun()

    exported = repo.export_all_detections()
    if exported:
        st.download_button(
            "⬇️ Export Full History (CSV)",
            data=pd.DataFrame(exported).to_csv(index=False).encode("utf-8"),
            file_name="ewaste_history_export.csv",
            mime="text/csv",
        )


def _render_report_center(detections: list[dict[str, Any]], settings: Settings) -> None:
    st.header("📄 Report Center")
    if not detections:
        st.info("Run detection on an image first to generate CSV and PDF reports.")
        return

    df = build_report_dataframe(detections)
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download CSV Report",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="ewaste_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with c2:
        annotated_img = None
        if st.session_state.get("last_annotated_bytes"):
            annotated_img = Image.open(io.BytesIO(st.session_state["last_annotated_bytes"]))
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            pdf_path = Path(tmp.name)
        create_pdf_report(detections, pdf_path, annotated_image=annotated_img)
        pdf_bytes = pdf_path.read_bytes()
        pdf_path.unlink(missing_ok=True)
        st.download_button(
            "⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name="ewaste_management_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


def _render_about() -> None:
    st.header("ℹ️ About E-Waste Vision AI")
    st.markdown(
        """
        **E-Waste Vision AI** is a modular computer vision platform built to assist with
        identifying electronic waste items, organizing recycling guidance, and generating
        structured audit reports.

        ### Technologies
        - **Object Detection:** Ultralytics YOLO11n (`yolo11n.pt`) + Roboflow Serverless E-Waste Model
        - **Post-Processing:** Tiled inference, adaptive dense-region scanning, class-aware IoU merging
        - **Web Dashboard:** Streamlit & Plotly
        - **Persistence & Reporting:** SQLite & ReportLab PDF
        """
    )


def main() -> None:
    _init_session_state()
    settings = get_settings()
    settings.ensure_directories()

    yolo_model, yolo_error = get_cached_yolo_model(str(settings.yolo_model_path))
    repo = HistoryRepository(settings.database_path)
    service = DetectionService(settings=settings, repository=repo)

    nav, config, retain_images = _render_sidebar(settings, yolo_model, yolo_error, repo)

    if nav == "🏠 Overview":
        _render_overview(settings, repo)
    elif nav == "🔍 AI Detection":
        _render_detection(service, yolo_model, config, retain_images)
    elif nav == "📦 Batch Processing":
        _render_batch(service, yolo_model, config, retain_images)
    elif nav == "📊 Analytics Dashboard":
        _render_analytics(st.session_state["last_detections"], repo)
    elif nav == "📚 Knowledge Center":
        _render_knowledge_center()
    elif nav == "💡 Smart Recommendations":
        _render_recommendations(st.session_state["last_detections"])
    elif nav == "🕒 Detection History":
        _render_history(repo)
    elif nav == "📄 Report Center":
        _render_report_center(st.session_state["last_detections"], settings)
    elif nav == "ℹ️ About Project":
        _render_about()


if __name__ == "__main__":
    main()
