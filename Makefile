.PHONY: setup run test lint format

setup:
	pip install -r requirements.txt

run:
	python main.py

test:
	python -m pytest tests/

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
