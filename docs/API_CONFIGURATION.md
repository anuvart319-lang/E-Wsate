# API Configuration

## Roboflow Serverless Inference

E-Waste Vision AI uses the Roboflow Serverless Inference API for specialized e-waste detection.

1. Create or log in to a Roboflow account and obtain your API key.
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Set your credentials in `.env`:
   ```env
   ROBOFLOW_API_KEY=your_api_key_here
   ROBOFLOW_MODEL_ID=e-waste-dataset-r0ojc/43
   ```

## Security Practices

- `.env` and `.streamlit/secrets.toml` are excluded from Git via `.gitignore`.
- `ROBOFLOW_API_KEY` is never logged, printed in error messages, or displayed in the Streamlit UI.
- If `ROBOFLOW_API_KEY` is unset, the app continues to function with YOLO11n and displays a clear warning in the **Pipeline Health** panel.
