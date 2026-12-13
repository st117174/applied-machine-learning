PYTHON ?= python3
export PYTHONPATH := src
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
.PHONY: reproduce train validation history check reports
reproduce: train
	$(MAKE) check
	$(MAKE) reports

train:
	@mkdir -p results
	$(PYTHON) src/observations.py
	$(PYTHON) src/train.py
	$(PYTHON) src/weighted.py
	$(PYTHON) src/controls.py
	$(PYTHON) src/scales.py
	$(PYTHON) src/evaluate.py
	$(PYTHON) src/compare.py
	$(MAKE) validation
	$(MAKE) history

validation:
	@mkdir -p results
	$(PYTHON) src/validation.py
	$(PYTHON) src/precision.py

history:
	$(PYTHON) src/history.py

check:
	@$(PYTHON) -W error -m unittest discover -s tests -v > results/checks.txt 2>&1 || { cat results/checks.txt; exit 1; }
	@cat results/checks.txt
	$(PYTHON) src/check_selection.py
	$(PYTHON) src/check_evaluation.py
	$(PYTHON) src/history.py --check

reports:
	$(PYTHON) src/report.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
