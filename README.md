# ♻️ E-Waste Vision

> **AI-powered electronic waste detection, analytics, and recycling recommendation system.**

E-Waste Vision combines **YOLO11n** and a **Roboflow** e-waste detection model in a multi-path, tiled inference pipeline to identify electronic waste items in images, assess their recyclability and hazards, and generate downloadable **CSV** and **PDF** management reports through a clean **Streamlit** interface.

---

## ✨ Key Features

- **Dual-Model & Tiled Detection**
  - Runs **YOLO11n** (`yolo11n.pt`) on full and tiled image views for general electronics.
  - Queries the **Roboflow** serverless e-waste model (`e-waste-dataset-r0ojc/43`) with adaptive dense-region tiling.
  - Merges overlapping predictions using class-aware IoU deduplication and false-positive verification.
- **Interactive Streamlit Dashboard**
  - **🔍 Detection** — Upload images or capture frames, run the detection pipeline, and inspect annotated bounding boxes.
  - **📊 Analytics** — View item counts, category distributions, and confidence summaries.
  - **ℹ️ E-Waste Information** — Browse handling guidance, material notes, and disposal recommendations for detected devices.
  - **📄 Report** — Export structured **CSV** and **PDF** (`reportlab`) management reports.

---

## 📁 Project Structure

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit web application (`E-Waste Vision`) |
| `ewaste_pipeline.py` | Core detection, tiled inference, IoU merge, verification, and CSV/PDF reporting pipeline |
| `E-waste.ipynb` | Original Google Colab development notebook |
| `yolo11n.pt` | Pretrained YOLO11n model weights |
| `.gitignore` | Ignores cache files, virtual environments, and generated `./outputs/` |

---

## 🚀 Quick Start (Local)

### 1. Clone the repository

```bash
git clone https://github.com/anuvart319-lang/E-Wsate.git
cd E-Wsate
```

### 2. Install dependencies

```bash
pip install ultralytics streamlit pandas numpy pillow requests reportlab opencv-python
```

### 3. Set your Roboflow API key

```bash
export ROBOFLOW_API_KEY="your_roboflow_api_key"
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🛠️ Tech Stack

- **Computer Vision:** Ultralytics YOLO11n, Roboflow Serverless Inference, OpenCV, Pillow
- **Web Interface:** Streamlit
- **Data & Reporting:** Pandas, NumPy, ReportLab
