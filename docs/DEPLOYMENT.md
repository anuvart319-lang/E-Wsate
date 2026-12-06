# Deployment Guide

## Local / Server Deployment

1. Set environment variables (never commit `.env`):
   - `ROBOFLOW_API_KEY`
   - `ROBOFLOW_MODEL_ID=e-waste-dataset-r0ojc/43`
   - `YOLO_MODEL_PATH=models/yolo11n.pt`
   - `DATABASE_PATH=data/ewaste_history.db`
2. Run Streamlit in headless mode:
   ```bash
   streamlit run app.py --server.port 8501 --server.headless true
   ```

## Streamlit Community Cloud

- Add `ROBOFLOW_API_KEY` in **App Settings -> Secrets** (or environment variables).
- Ensure `models/yolo11n.pt` (5.4 MB) is accessible or downloaded on startup.
- Note that ephemeral container storage resets local SQLite files on redeployment unless backed by external storage.

## Resource Considerations

- YOLO11n inference runs efficiently on CPU for single images, and accelerates on CUDA or Apple Silicon MPS when available.
- Large images with tiling enabled increase inference time proportionally to the number of tiles.
