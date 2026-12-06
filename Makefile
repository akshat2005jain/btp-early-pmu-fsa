PYTHON ?= .venv/bin/python3
PYTHONPATH_ENV := PYTHONPATH=src

.PHONY: summary docs check-docs test pdfs

summary:
	$(PYTHONPATH_ENV) $(PYTHON) scripts/build_summary.py

docs: summary
	$(PYTHONPATH_ENV) $(PYTHON) scripts/render_docs.py

check-docs:
	$(PYTHONPATH_ENV) $(PYTHON) scripts/render_docs.py --check

test:
	$(PYTHONPATH_ENV) $(PYTHON) -m pytest tests/ -q

pdfs: docs
	$(PYTHONPATH_ENV) $(PYTHON) scripts/build_pdfs.py
