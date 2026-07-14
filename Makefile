.PHONY: install test lint demo clean

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src scripts tests

# Reproduce the committed demo figures from synthetic data (no download).
demo:
	python scripts/run_pipeline.py --synthetic --subjects 15 --output-dir figures

# Run the real Sleep-EDF pipeline (downloads recordings on first use).
# Example: make real SUBJECTS="0 1 2 3 4"
SUBJECTS ?= 0 1 2 3 4
real:
	python scripts/run_pipeline.py --subjects $(SUBJECTS)

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -f figures/*.png figures/*.json
