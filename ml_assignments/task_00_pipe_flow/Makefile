PYTHON ?= python3
export SOURCE_DATE_EPOCH ?= 1797206400
export PYTHONPATH := src
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: reproduce test audit experiment reports
reproduce: test audit experiment
	$(MAKE) reports

test:
	@mkdir -p results
	@$(PYTHON) -m unittest discover -s tests -v > results/tests.txt 2>&1 || { cat results/tests.txt; exit 1; }
	@cat results/tests.txt

audit:
	$(PYTHON) scripts/audit.py

experiment:
	$(PYTHON) -m pipe_flow.experiment

reports:
	$(PYTHON) scripts/report_tables.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
