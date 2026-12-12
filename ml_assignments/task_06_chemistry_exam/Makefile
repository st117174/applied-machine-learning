PYTHON ?= python3
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: reproduce train check reports study papers score replay
reproduce:
	$(MAKE) train
	$(MAKE) check
	$(PYTHON) src/check.py --papers
	$(PYTHON) src/verify_extension.py --papers
	$(PYTHON) src/study_check.py --papers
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
	$(MAKE) study
study:
	@mkdir -p results
	$(PYTHON) src/practice.py
	$(PYTHON) src/study_check.py --inputs
	@$(PYTHON) -u src/study_train.py > results/block_train.txt 2>&1 || { cat results/block_train.txt; exit 1; }
	@cat results/block_train.txt
	@$(PYTHON) -u src/study_validation.py > results/block_validation.txt 2>&1 || { cat results/block_validation.txt; exit 1; }
	@cat results/block_validation.txt
	$(PYTHON) src/study_rows.py
	$(PYTHON) src/study_recall.py
	$(PYTHON) src/study_diagnostic.py
	$(PYTHON) src/verbal.py
	$(MAKE) papers
papers:
	@$(PYTHON) -u src/study_exam.py > results/block_run.txt 2>&1 || { cat results/block_run.txt; exit 1; }
	@cat results/block_run.txt
	$(MAKE) score
score:
	$(PYTHON) src/study_score.py
replay:
	$(PYTHON) src/replay.py
check:
	$(PYTHON) src/check.py
	$(PYTHON) src/verify_extension.py
	$(PYTHON) src/study_check.py
reports:
	$(PYTHON) src/report.py
	$(PYTHON) src/extension_report.py
	cd reports && tectonic report_ru.tex
	cd reports && tectonic report_en.tex
	cp reports/report_ru.pdf report.pdf
