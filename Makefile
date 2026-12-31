PYTHON ?= python3
SRC_DIR := src/documind

.PHONY: help install install-dev lint format typecheck test clean check

help:
	@echo "DocuMind development targets:"
	@echo "  install      Install package in editable mode"
	@echo "  install-dev  Install package with dev dependencies"
	@echo "  lint         Run ruff linter"
	@echo "  format       Run ruff formatter"
	@echo "  typecheck    Run mypy strict type checking"
	@echo "  test         Run pytest test suite"
	@echo "  check        Run lint, typecheck, and test"
	@echo "  clean        Remove build and cache artifacts"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check $(SRC_DIR) tests

format:
	$(PYTHON) -m ruff format $(SRC_DIR) tests

typecheck:
	$(PYTHON) -m mypy $(SRC_DIR)

test:
	$(PYTHON) -m pytest

check: lint typecheck test

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name "__pycache__" -exec rm -rf {} +
