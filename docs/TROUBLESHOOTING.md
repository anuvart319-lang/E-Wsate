# Troubleshooting

| Issue | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `YOLO11n: Unavailable` in sidebar | Missing `models/yolo11n.pt` | Ensure `models/yolo11n.pt` exists or update `YOLO_MODEL_PATH` in `.env`. See `models/README.md`. |
| `Roboflow API Key: Not Configured` | `ROBOFLOW_API_KEY` unset | Copy `.env.example` to `.env` and set `ROBOFLOW_API_KEY`. |
| `Roboflow API rate limit exceeded` | HTTP 429 from Roboflow | Wait briefly, or disable `Enable Roboflow Adaptive Scan` in the sidebar to reduce API calls. |
| `Roboflow API request timed out` | Slow network or large image | Increase `ROBOFLOW_TIMEOUT` in `.env` or resize the input image. |
| Image upload rejected | Corrupted, tiny (`<32px`), oversized (`>20MB`), or unsupported format | Convert to PNG/JPG within `32..8192 px` and under `20 MB`. |
| `SQLite DB: Error` | Invalid `DATABASE_PATH` or permissions | Ensure the parent directory of `DATABASE_PATH` is writable. |
| `Port 8501 is not available` | Another Streamlit instance is running | Stop the existing process or run with `--server.port 8502`. |
