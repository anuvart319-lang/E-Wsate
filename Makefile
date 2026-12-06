.PHONY: install dev test lint run clean

install:
	python3 -m pip install -r requirements.txt

dev:
	python3 -m pip install -r requirements-dev.txt

test:
	python3 -m pytest -v

lint:
	python3 -m ruff check app.py config src tests

run:
	python3 -m streamlit run app.py

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find src tests config -name "__pycache__" -type d -exec rm -rf {} +
