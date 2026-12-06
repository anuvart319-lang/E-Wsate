# Security Policy

## Credential & API Key Handling

- Never commit `.env`, `.streamlit/secrets.toml`, or hardcoded `ROBOFLOW_API_KEY` values.
- The application reads `ROBOFLOW_API_KEY` from environment variables via `config/settings.py`.
- Error messages and logs are designed to omit API keys and query parameters containing secrets.

## Reporting a Vulnerability

If you discover a security issue (such as accidental credential exposure or unsafe file handling), please open a private report to the repository maintainer or file a minimal issue without posting sensitive details publicly.
