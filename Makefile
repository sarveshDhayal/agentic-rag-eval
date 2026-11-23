.PHONY: help install pipeline test app ablations plots clean

help:
	@echo "Agentic RAG Benchmark Project - Make Commands:"
	@echo "  make install    - Install required dependencies"
	@echo "  make pipeline   - Run full end-to-end evaluation benchmark"
	@echo "  make test       - Run full unit and integration test suite"
	@echo "  make app        - Launch local Streamlit interactive dashboard"
	@echo "  make ablations  - Run chunking, top-k, and query rewriter ablations"
	@echo "  make plots      - Generate publication evaluation figures"
	@echo "  make clean      - Clean cache and temporary files"

install:
	pip install -r requirements.txt

pipeline:
	python3 scripts/run_eval_harness.py

test:
	python3 -m unittest discover tests

app:
	python3 -m streamlit run app.py

ablations:
	python3 scripts/run_ablations.py

plots:
	python3 scripts/generate_plots.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache
