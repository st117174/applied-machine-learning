PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: reproduce prepare train evaluate reports check
reproduce:
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) evaluate
	$(MAKE) check
	$(MAKE) reports
prepare:
	$(PYTHON) src/prepare.py
train:
	@$(PYTHON) src/study.py > results/training.txt 2>&1 || { cat results/training.txt; exit 1; }
	@cat results/training.txt
	$(PYTHON) src/extension.py
evaluate:
	$(PYTHON) src/evaluate.py
reports:
	$(PYTHON) src/figures.py
	$(PYTHON) src/tables.py
	$(PYTHON) src/extension_report.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
check:
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) src/verify_extension.py
