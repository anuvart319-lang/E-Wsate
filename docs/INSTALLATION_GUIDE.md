# Installation Guide

## Prerequisites

- Python 3.10 or higher
- `pip`
- Optional: A Roboflow API key for specialized e-waste cloud inference

## macOS / Linux

```bash
git clone https://github.com/anuvart319-lang/E-Wsate.git
cd E-Wsate
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Windows (PowerShell)

```powershell
git clone https://github.com/anuvart319-lang/E-Wsate.git
cd E-Wsate
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

## Running the App

```bash
streamlit run app.py
```

The dashboard will be available at `http://localhost:8501`.
