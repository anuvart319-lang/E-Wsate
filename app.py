import os
import tempfile
from collections import Counter

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image

from ultralytics import YOLO


# ======================================================================
# PAGE CONFIG
# ======================================================================

st.set_page_config(
    page_title="E-Waste Vision",
    page_icon="♻️",
    layout="wide"
)


# ======================================================================
# LOAD MODELS
# ======================================================================

@st.cache_resource
def load_yolo_model():

    return YOLO("yolo11n.pt")


model = load_yolo_model()


# ======================================================================
# ROBOFLOW CONFIGURATION
# ======================================================================

MODEL_ID = "e-waste-dataset-r0ojc/43"

ROBOFLOW_API_KEY = os.environ.get(
    "ROBOFLOW_API_KEY",
    ""
)


# ======================================================================
# IMPORT PIPELINE
# ======================================================================

# The Streamlit app receives the tested pipeline through this module.
# The runtime build below will create a local pipeline module.
#
# These imports are intentionally kept together so missing dependencies
# are easy to identify.

try:

    from ewaste_pipeline import (
        run_complete_detection_fixed,
        draw_detections,
        build_report_dataframe,
        save_csv_report,
        create_pdf_report
    )

except Exception as e:

    st.error(
        "Detection pipeline module could not be loaded."
    )

    st.exception(e)

    st.stop()


# ======================================================================
# HEADER
# ======================================================================

st.title("♻️ E-Waste Vision")

st.markdown(
    """
    ### Intelligent E-Waste Detection & Management System

    Detect electronic waste using multiple pretrained computer-vision
    models, verify detections, classify e-waste categories, and generate
    management reports.
    """
)


# ======================================================================
# SIDEBAR
# ======================================================================

with st.sidebar:

    st.header("⚙️ Configuration")

    st.write(
        "### Detection Models"
    )

    st.success(
        "YOLO11n ✓"
    )

    st.success(
        "Roboflow E-Waste ✓"
    )

    st.caption(
        f"Roboflow model: {MODEL_ID}"
    )

    if ROBOFLOW_API_KEY:

        st.success(
            "Roboflow API key loaded ✓"
        )

    else:

        st.warning(
            "Roboflow API key not found."
        )

    st.divider()

    st.info(
        """
        The system uses pretrained models only.
        No custom model training is performed inside
        the Streamlit application.
        """
    )


# ======================================================================
# TABS
# ======================================================================

tab_detection, tab_analytics, tab_info, tab_report = st.tabs(
    [
        "🔍 Detection",
        "📊 Analytics",
        "ℹ️ E-Waste Information",
        "📄 Report"
    ]
)


# ======================================================================
# SESSION STATE
# ======================================================================

if "final_detections" not in st.session_state:

    st.session_state.final_detections = []

if "input_image" not in st.session_state:

    st.session_state.input_image = None

if "annotated_image" not in st.session_state:

    st.session_state.annotated_image = None


# ======================================================================
# DETECTION TAB
# ======================================================================

with tab_detection:

    st.header("🔍 E-Waste Detection")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.session_state.input_image = image

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Original Image"
            )

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader(
                "Detection"
            )

            detect_button = st.button(
                "🚀 Run E-Waste Detection",
                type="primary",
                use_container_width=True
            )

        if detect_button:

            if not ROBOFLOW_API_KEY:

                st.error(
                    "Roboflow API key is not configured."
                )

                st.info(
                    "Set ROBOFLOW_API_KEY before running detection."
                )

                st.stop()

            with st.spinner(
                "Running YOLO11n + tiled detection + "
                "Roboflow + adaptive detection..."
            ):

                try:

                    detections = run_complete_detection_fixed(
                        image=image,
                        model=model,
                        api_key=ROBOFLOW_API_KEY,
                        model_id=MODEL_ID
                    )

                    # --------------------------------------------------
                    # Normalize result structure
                    # --------------------------------------------------

                    if isinstance(
                        detections,
                        dict
                    ):

                        for key in [
                            "detections",
                            "final_detections",
                            "results",
                            "objects"
                        ]:

                            if isinstance(
                                detections.get(key),
                                list
                            ):

                                detections = detections[key]
                                break

                    if not isinstance(
                        detections,
                        list
                    ):

                        detections = []

                    # --------------------------------------------------
                    # Keep only dictionaries
                    # --------------------------------------------------

                    detections = [
                        d
                        for d in detections
                        if isinstance(d, dict)
                    ]

                    # --------------------------------------------------
                    # Object IDs
                    # --------------------------------------------------

                    for index, detection in enumerate(
                        detections,
                        start=1
                    ):

                        detection["object_id"] = index

                    st.session_state.final_detections = detections

                    # --------------------------------------------------
                    # Annotation
                    # --------------------------------------------------

                    annotated = draw_detections(
                        image,
                        detections
                    )

                    st.session_state.annotated_image = annotated

                    st.success(
                        f"Detection complete — "
                        f"{len(detections)} objects detected."
                    )

                except Exception as e:

                    st.error(
                        "Detection failed."
                    )

                    st.exception(e)

        # --------------------------------------------------------------
        # Display results
        # --------------------------------------------------------------

        detections = st.session_state.final_detections

        if detections:

            st.divider()

            st.subheader(
                "🎯 Detection Results"
            )

            result_col1, result_col2 = st.columns(
                [2, 1]
            )

            with result_col1:

                if st.session_state.annotated_image is not None:

                    st.image(
                        st.session_state.annotated_image,
                        caption="Detected E-Waste Objects",
                        use_container_width=True
                    )

            with result_col2:

                total_objects = len(
                    detections
                )

                high_confidence = sum(
                    float(
                        d.get(
                            "confidence",
                            0
                        )
                    ) >= 0.50
                    for d in detections
                )

                low_confidence = (
                    total_objects -
                    high_confidence
                )

                verified = sum(
                    bool(
                        d.get(
                            "model_agreement",
                            False
                        )
                    )
                    for d in detections
                )

                st.metric(
                    "Total Objects",
                    total_objects
                )

                st.metric(
                    "High Confidence",
                    high_confidence
                )

                st.metric(
                    "Low Confidence",
                    low_confidence
                )

                st.metric(
                    "Multi-Model Verified",
                    verified
                )

            # ----------------------------------------------------------
            # Detection table
            # ----------------------------------------------------------

            st.subheader(
                "📋 Detection Details"
            )

            report_df = build_report_dataframe(
                detections
            )

            st.dataframe(
                report_df,
                use_container_width=True,
                hide_index=True
            )


# ======================================================================
# ANALYTICS TAB
# ======================================================================

with tab_analytics:

    st.header(
        "📊 E-Waste Analytics"
    )

    detections = st.session_state.final_detections

    if not detections:

        st.info(
            "Run detection first to populate analytics."
        )

    else:

        names = []

        for detection in detections:

            name = detection.get(
                "ewaste_name",
                detection.get(
                    "class_name",
                    detection.get(
                        "raw_class",
                        "Unknown"
                    )
                )
            )

            names.append(name)

        counts = Counter(
            names
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "Objects by Category"
            )

            chart_df = pd.DataFrame(
                {
                    "Category": list(
                        counts.keys()
                    ),
                    "Count": list(
                        counts.values()
                    )
                }
            )

            st.bar_chart(
                chart_df.set_index(
                    "Category"
                )
            )

        with col2:

            st.subheader(
                "Confidence Distribution"
            )

            confidence_df = pd.DataFrame(
                {
                    "Object": [
                        f"Object {i + 1}"
                        for i in range(
                            len(detections)
                        )
                    ],
                    "Confidence": [
                        float(
                            d.get(
                                "confidence",
                                0
                            )
                        ) * 100
                        for d in detections
                    ]
                }
            )

            st.bar_chart(
                confidence_df.set_index(
                    "Object"
                )
            )


# ======================================================================
# E-WASTE INFORMATION TAB
# ======================================================================

with tab_info:

    st.header(
        "ℹ️ E-Waste Information"
    )

    detections = st.session_state.final_detections

    if not detections:

        st.info(
            "Run detection first to view object-specific information."
        )

    else:

        for detection in detections:

            name = detection.get(
                "ewaste_name",
                detection.get(
                    "class_name",
                    detection.get(
                        "raw_class",
                        "Unknown"
                    )
                )
            )

            confidence = float(
                detection.get(
                    "confidence",
                    0
                )
            )

            with st.expander(
                f"♻️ {name} — "
                f"{confidence * 100:.2f}%"
            ):

                info_col1, info_col2 = st.columns(2)

                with info_col1:

                    st.write(
                        "**Category**"
                    )

                    st.write(
                        detection.get(
                            "category",
                            "N/A"
                        )
                    )

                    st.write(
                        "**Materials**"
                    )

                    st.write(
                        detection.get(
                            "materials",
                            "N/A"
                        )
                    )

                    st.write(
                        "**Handling Concern**"
                    )

                    st.write(
                        detection.get(
                            "handling_concern",
                            "N/A"
                        )
                    )

                with info_col2:

                    st.write(
                        "**Recommended Action**"
                    )

                    st.write(
                        detection.get(
                            "recommended_action",
                            "N/A"
                        )
                    )

                    st.write(
                        "**Reuse Guidance**"
                    )

                    st.write(
                        detection.get(
                            "reuse_guidance",
                            "N/A"
                        )
                    )

                    st.write(
                        "**Disposal Guidance**"
                    )

                    st.write(
                        detection.get(
                            "disposal_guidance",
                            "N/A"
                        )
                    )


# ======================================================================
# REPORT TAB
# ======================================================================

with tab_report:

    st.header(
        "📄 E-Waste Management Report"
    )

    detections = st.session_state.final_detections

    if not detections:

        st.info(
            "Run detection first to generate reports."
        )

    else:

        report_df = build_report_dataframe(
            detections
        )

        st.dataframe(
            report_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # --------------------------------------------------------------
        # CSV
        # --------------------------------------------------------------

        with tempfile.TemporaryDirectory() as temp_dir:

            csv_path = os.path.join(
                temp_dir,
                "e_waste_report.csv"
            )

            pdf_path = os.path.join(
                temp_dir,
                "e_waste_management_report.pdf"
            )

            save_csv_report(
                detections,
                csv_path
            )

            create_pdf_report(
                detections,
                pdf_path,
                title="E-Waste Vision — E-Waste Management Report"
            )

            with open(
                csv_path,
                "rb"
            ) as file:

                st.download_button(
                    "⬇️ Download CSV Report",
                    data=file.read(),
                    file_name="e_waste_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with open(
                pdf_path,
                "rb"
            ) as file:

                st.download_button(
                    "📄 Download PDF Report",
                    data=file.read(),
                    file_name="e_waste_management_report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )


# ======================================================================
# FOOTER
# ======================================================================

st.divider()

st.caption(
    "♻️ E-Waste Vision | "
    "Pretrained YOLO11n + Roboflow E-Waste Detection"
)
