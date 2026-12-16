PYTHON ?= python3
PORT ?= 8080

.PHONY: help reproduce test dashboard verify

help:
	@echo "Available targets:"
	@echo "  make reproduce   Recompute Exp 1–9 statistical benchmarks & regenerate all 4 paper figures from evaluation_data/"
	@echo "  make test        Run all CPU unit tests (normalization, data leakage, adapter switch, statistics)"
	@echo "  make dashboard   Launch interactive local evaluation dashboard on http://127.0.0.1:$(PORT)"
	@echo "  make verify      Run tests + full figure/benchmark reproduction + syntax check"

reproduce:
	$(PYTHON) analysis/statistical_analysis.py
	$(PYTHON) analysis/render_paper_figures.py

test:
	$(PYTHON) -m unittest discover -s tests -v

dashboard:
	$(PYTHON) dashboard/app.py --port $(PORT)

verify: test reproduce
	$(PYTHON) -m py_compile curation/*.py training/*.py serving/*.py robot_eval/*.py analysis/*.py dashboard/*.py tests/*.py
	$(PYTHON) dashboard/app.py --check
	@echo "ALL CHECKS PASSED."
