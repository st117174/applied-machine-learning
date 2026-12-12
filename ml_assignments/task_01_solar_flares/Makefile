PYTHON ?= python3
export PYTHONPATH := src
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
.PHONY: reproduce train check reports
reproduce: train
	$(MAKE) check
	$(MAKE) reports
train:
	@mkdir -p results
	$(PYTHON) src/train_counts.py
	$(PYTHON) src/experiment.py
	$(PYTHON) src/extension.py
	$(PYTHON) src/profile_audit.py
	$(PYTHON) src/score_counts.py
check:
	@$(PYTHON) -m unittest discover -s tests -v > results/checks.txt 2>&1 || { cat results/checks.txt; exit 1; }
	@cat results/checks.txt
	$(PYTHON) src/verify_extension.py
	$(PYTHON) src/verify_counts.py
reports:
	$(PYTHON) src/report.py
	$(PYTHON) src/extension_report.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
