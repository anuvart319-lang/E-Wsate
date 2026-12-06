# Contributing to E-Waste Vision AI

Thank you for your interest in contributing to **E-Waste Vision AI**.

## Development Setup

1. Clone the repository and create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```
2. Copy `.env.example` to `.env` if testing with Roboflow locally.
3. Run linting and tests before opening a pull request:
   ```bash
   ruff check app.py config src tests
   pytest -v
   ```

## Guidelines

- Keep functions modular, type-annotated, and documented with concise docstrings.
- Never commit `.env`, API keys, local SQLite databases, or generated reports.
- Add or update unit tests under `tests/` for any new or modified behavior.
- Use mocked model/API responses in unit tests so CI runs offline without credentials.
