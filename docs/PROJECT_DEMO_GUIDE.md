# Project Demonstration Guide — E-Waste Vision AI

## 1. Recommended 1–2 Minute Presentation Script

> "Hi, I'm presenting **E-Waste Vision AI**, an electronic waste detection and recycling guidance platform built with Python, YOLO11n, Roboflow, Streamlit, and SQLite.
>
> One of the biggest challenges in e-waste sorting is that a single general-purpose detector misses specialized components like PCBs or batteries, while dense piles of electronics have small overlapping objects. To solve this, our pipeline runs four complementary inference paths—YOLO11n full-image and tiled scans alongside Roboflow full-image and adaptive dense-region scans—then normalizes bounding boxes, deduplicates overlaps using class-aware IoU merging, and records multi-model verification without artificially inflating confidence scores.
>
> Each detected item is mapped to a 28-device knowledge base for reuse, repair, recycling, battery, and data-erasure guidance, persisted in SQLite, visualized in Plotly analytics, and exported as CSV or PDF audit reports."

---

## 2. Step-by-Step Live Demo Sequence

1. **Open E-Waste Vision AI** (`http://localhost:8501` or `8502`) and show the **Overview** page + **Pipeline Health** sidebar (`YOLO11n: Loaded`, `Roboflow API Key: Configured`, `SQLite DB: Ready`).
2. **Upload an E-Waste Image** in **🔍 AI Detection** (e.g., a desk with a laptop, phone, keyboard, and mouse).
3. **Run Detection** and show the side-by-side **Original vs. Annotated** comparison with bounding boxes.
4. **Inspect the Detection Table** showing `Detection ID`, `Device`, `Category`, `Confidence`, `Verification Status`, and `Model Sources`.
5. **Expand Model Comparison** to show raw **YOLO11n vs. Roboflow** counts and spatial overlap.
6. **Explain Verification** — highlight how `Verified by multiple models` records agreement without inflating confidence, and how unmapped items are flagged `Needs manual verification`.
7. **Open 💡 Smart Recommendations** to show battery-handling warnings, data-removal reminders, and the physical-inspection disclaimer.
8. **Open 📊 Analytics Dashboard** to show category distribution, confidence histogram, source breakdown, and historical SQLite trends.
9. **Open 🕒 Detection History** to search, filter, inspect, or delete stored sessions.
10. **Open 📄 Report Center** and download a **CSV** or **PDF** management report.

---

## 3. Manual Screenshot Capture Checklist (`assets/screenshots/`)

Capture these 8 genuine screenshots while running `streamlit run app.py` and save them under `assets/screenshots/`:

1. `01_home_dashboard.png` — Overview page with sidebar health metrics
2. `02_ai_detection_input.png` — Image upload & sidebar settings
3. `03_detection_annotated.png` — Original vs. Annotated bounding-box output
4. `04_detection_table.png` — Detection results table & Model Comparison expander
5. `05_analytics_dashboard.png` — Plotly charts & environmental insights
6. `06_smart_recommendations.png` — Reuse/repair/recycling & safety warnings
7. `07_detection_history.png` — SQLite session table & inspection view
8. `08_pdf_report.png` — Rendered PDF report preview
