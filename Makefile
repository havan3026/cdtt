.PHONY: setup test lint demo ui eval

setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,ui,docx]"

test:
	.venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check src tests

demo:
	.venv/bin/quycheneu ui --demo

ui:
	.venv/bin/quycheneu ui

eval:
	.venv/bin/quycheneu eval
