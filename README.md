# ♻️ E-Waste Vision AI

**AI-powered electronic waste detection, multi-model verification, and intelligent recycling recommendation platform using YOLO11n, Roboflow, computer vision, SQLite, and Streamlit.**

---

## 1. Overview & Problem Statement

Improper disposal of electronic waste (e-waste) poses environmental and data-security risks due to lithium-ion batteries, heavy metals, and personal data stored on discarded devices. **E-Waste Vision AI** helps users, recyclers, and collection centers identify electronic waste items from images, verify predictions across two complementary computer-vision models, review material and safety guidance, and generate structured CSV and PDF audit reports.

## 2. Objectives

- Combine local **YOLO11n** inference with a specialized **Roboflow** e-waste detection model (`e-waste-dataset-r0ojc/43`).
- Improve small-object recall in dense scenes using **tiled** and **coarse-to-fine adaptive inference**.
- Preserve original confidence scores while recording **multi-model agreement** and flagging **unknown/unsupported** objects for manual review.
- Provide a clean, modular Python codebase with SQLite persistence, automated tests, and CI.

---

## 3. Main Features

- **Dual-Model & Tiled Detection:** Full-image + tiled YOLO11n (`models/yolo11n.pt`) paired with full-image + adaptive dense-region Roboflow inference.
- **Class-Aware IoU Merging & Verification:** Deduplicates overlapping detections across models and assigns transparent statuses (`Verified by multiple models`, `Detected by a single model`, `Low confidence`, `Needs manual verification`).
- **Unknown Object Handling:** Unmapped detections are preserved as `Unknown / Unsupported` with manual inspection guidance rather than silently dropped.
- **9-Section Streamlit Dashboard:**
  1. `Overview` — System summary & SQLite metrics
  2. `AI Detection` — Single-image upload, optional webcam capture, visual comparison, model comparison
  3. `Batch Processing` — Multi-image processing with progress bar & batch CSV export
  4. `Analytics Dashboard` — Interactive Plotly charts & battery/storage device counts
  5. `Knowledge Center` — Searchable 28-device e-waste catalog
  6. `Smart Recommendations` — Reuse, repair, recycling, battery & data-removal warnings
  7. `Detection History` — SQLite session browser, search, category filter, deletion & CSV export
  8. `Report Center` — Downloadable CSV and ReportLab PDF reports
  9. `About Project` — Architecture, stack, and limitations
- **Image Quality Validation:** Rejects empty, corrupted, tiny (`< 32 px`), oversized (`> 8192 px` or `> 20 MB`), or unsupported files.

---

## 4. Screenshots

Genuine application screenshots will be added to `assets/screenshots/` after capturing live UI sessions.

---

## 5. System Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)"] --> SVC["DetectionService (services/)"]
    UI --> REPO["HistoryRepository (database/)"]
    UI --> AN["Analytics & Plotly (analytics/)"]
    UI --> REP["CSV & PDF Reports (reporting/)"]
    SVC --> VAL["Image Validators (utils/)"]
    SVC --> PIPE["Detection Pipeline (detection/)"]
    PIPE --> YOLO["YOLO11n (Full + Tiled)"]
    PIPE --> RF["Roboflow API (Full + Adaptive)"]
    PIPE --> MERGE["Class-Aware IoU Merger"]
    MERGE --> VER["Verification & Classifier"]
    VER --> DB["E-Waste Knowledge Base (recommendations/)"]
    SVC --> REPO
    REPO --> SQLITE[("SQLite DB")]
```

## 6. Detection Workflow

```mermaid
flowchart TD
    IMG["Input Image"] --> VAL["Image Validation"]
    VAL --> YF["YOLO11n Full Inference"]
    VAL --> YT["YOLO11n Tiled Inference"]
    VAL --> RFF["Roboflow Full Inference"]
    RFF --> DENSE["Dense Region Detection"]
    DENSE --> RFA["Roboflow Adaptive Tiled Inference"]
    YF --> NORM["BBox & Source Normalization"]
    YT --> NORM
    RFF --> NORM
    RFA --> NORM
    NORM --> MERGE["Class-Aware IoU Merging"]
    MERGE --> VER["Verification & Classification"]
    VER --> OUT["Annotated Image, Analytics, History & Reports"]
```

---

## 7. Technology Stack

- **Computer Vision:** Ultralytics YOLO11n, Roboflow Serverless Inference, OpenCV, Pillow
- **Web UI & Visualization:** Streamlit, Plotly
- **Data, Persistence & Reporting:** Pandas, NumPy, SQLite, ReportLab
- **Configuration, Quality & CI:** `python-dotenv`, `pytest`, `ruff`, GitHub Actions

---

## 8. Project Structure

```text
E-Waste/
├── app.py                          # Streamlit entry point
├── config/
│   └── settings.py                 # Environment configuration (.env)
├── src/ewaste_vision/
│   ├── detection/                  # YOLO, Roboflow, tiling, adaptive, IoU merge, verification
│   ├── classification/             # Label normalization & canonical e-waste mapping
│   ├── recommendations/            # 28-device knowledge base & recommendation engine
│   ├── analytics/                  # Summary metrics, model comparison & Plotly charts
│   ├── reporting/                  # CSV & ReportLab PDF generators
│   ├── database/                   # SQLite schema & HistoryRepository
│   ├── services/                   # DetectionService orchestrator
│   └── utils/                      # BBox math, image utils, validators, logging
├── models/                         # yolo11n.pt & model weight documentation
├── data/                           # SQLite DB location (gitignored)
├── notebooks/                      # Original Colab notebook (E-waste.ipynb)
├── tests/                          # Pytest unit tests (mocked YOLO/Roboflow)
├── docs/                           # Architecture, technical, API, DB, user & troubleshooting guides
├── assets/diagrams/                # Reusable Mermaid diagram sources
└── .github/workflows/ci.yml        # GitHub Actions (ruff + pytest)
```

---

## 9. Installation & Setup

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/anuvart319-lang/E-Wsate.git
cd E-Wsate
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your Roboflow key:

```env
ROBOFLOW_API_KEY=your_api_key_here
ROBOFLOW_MODEL_ID=e-waste-dataset-r0ojc/43
YOLO_MODEL_PATH=models/yolo11n.pt
DATABASE_PATH=data/ewaste_history.db
CONFIDENCE_THRESHOLD=0.20
LOG_LEVEL=INFO
```

### 3. Model weights

Pretrained `yolo11n.pt` (5.4 MB) is located at `models/yolo11n.pt`. See [models/README.md](models/README.md) for licensing and download instructions if missing.

---

## 10. Running the Application & Tests

### Run Streamlit

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Run Tests & Linting

```bash
pip install -r requirements-dev.txt
ruff check app.py config src tests
pytest -v
```

### Example Output

Each detected item produces a structured record containing `object_id`, `ewaste_name`, `category`, `confidence`, `verification_status`, `sources`, `materials`, `handling_concern`, `recommended_action`, and `disposal_guidance`, exported cleanly to CSV and A4 PDF reports.

---

## 11. Limitations & Future Scope

- **Limitations:** Uses pretrained COCO YOLO11n + external Roboflow API (`e-waste-dataset-r0ojc/43`); no labeled benchmark dataset is included; visual detection cannot assess internal battery health or physical damage. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
- **Future Scope:** Curate a labeled evaluation dataset, fine-tune an open-weight e-waste YOLO model, and add Weighted Boxes Fusion (WBF). See [docs/FUTURE_SCOPE.md](docs/FUTURE_SCOPE.md).

---

## 12. Contributing, License & Acknowledgements

- See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
- Licensed under the [MIT License](LICENSE) (note: `models/yolo11n.pt` is subject to Ultralytics AGPL-3.0 / Enterprise licensing).
- Built by **anuvart319-lang** using Ultralytics YOLO11, Roboflow, Streamlit, Plotly, and ReportLab.
