PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: reproduce train check reports
reproduce:
	$(MAKE) train
	$(MAKE) check
	$(PYTHON) src/check.py --papers
	$(PYTHON) src/verify_extension.py --papers
	$(MAKE) reports
train:
	@mkdir -p results
	$(PYTHON) src/examples.py
	@$(PYTHON) src/train.py > results/train.txt 2>&1 || { cat results/train.txt; exit 1; }
	@cat results/train.txt
	@$(PYTHON) src/evaluate.py > results/run.txt 2>&1 || { cat results/run.txt; exit 1; }
	@cat results/run.txt
	$(PYTHON) src/corpus.py
	@$(PYTHON) -u src/extension.py > results/chemistry_train.txt 2>&1 || { cat results/chemistry_train.txt; exit 1; }
	@cat results/chemistry_train.txt
	@$(PYTHON) -u src/exam.py > results/chemistry_run.txt 2>&1 || { cat results/chemistry_run.txt; exit 1; }
	@cat results/chemistry_run.txt
	$(PYTHON) src/comparison.py
	$(PYTHON) src/isolated.py
check:
	$(PYTHON) src/check.py
	$(PYTHON) src/verify_extension.py
reports:
	$(PYTHON) src/report.py
	$(PYTHON) src/extension_report.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
