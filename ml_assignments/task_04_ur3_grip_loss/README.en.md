# Grip loss in the UR3 industrial manipulator

Saint Petersburg State University, Faculty of Mathematics and Mechanics. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174. Machine Learning in Mechanics, assignment 4, variant 24.

[English report](report_en.pdf) · [Russian report](report.pdf) · [Русское описание](README.ru.md) · [Requirements map](CHECKLIST.md) · [Data and licence](data/README.md)

## Main result

The selected multilayer perceptron has two hidden layers of 32 units. It combines the 19 concurrent signals and 22 functions of these signals. Five fitted models contribute equal weights to the score. The threshold of 0.37095583081245426 comes solely from calibration cycles, with an assumed false positive budget of 2% of negative records. The target describes grip loss at the instant recorded.

| Test | TP | FN | FP | TN | Recall | FPR | AP | Affected cycles detected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I, unseen morning cycles | 10 | 17 | 12 | 488 | 37.0% | 2.40% | 0.418 | 5 of 5 |
| T, transfer | 20 | 93 | 3 | 4427 | 17.7% | 0.068% | 0.366 | 18 of 29 |

The network ranks records more effectively than logistic regression on raw inputs. Its advantage over boosting is inconclusive. The observed false positive rate exceeds the budget on I. Most positive records are missed on T. Further independent validation of the threshold is necessary.

## Reproduction

Run the following inside `ml_assignments/task_04_ur3_grip_loss`. The reference environment is CPython 3.14.3 on macOS arm64 with a single CPU thread on Apple M3. Install [Tectonic 0.17.0](https://tectonic-typesetting.github.io/) on PATH. The first compilation may download standard packages and fonts. The dataset and plot font are included. Once dependencies are installed, `python run.py` performs the entire calculation.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
tectonic --version
python run.py
```

| Command | Scope |
|---|---|
| `python run.py` | Read XLSX, audit, partition, search, lock models and thresholds, test, run diagnostics, verify results and build both reports |
| `python run.py train` | Recompute all experiments and save evidence |
| `python run.py check` | Independently verify group splits, histories, weights, pipelines, predictions, thresholds, metrics and intervals without fitting |
| `python run.py report` | Regenerate both reports, including figures and tables, from saved results |

A full run overwrites derived files. A clean run needs `run.py`, `requirements.txt`, `PROTOCOL.md`, `PROTOCOL.sha256`, `ADDENDA.md`, `data/`, `src/`, the TEX and STY sources in `report/` and `report/fonts/`. The directories `results/`, `report/generated/` and the three report PDFs are rebuilt. Runtimes are measured on each run and can change the bytes of regenerated reports. Typesetting uses a fixed date. Different processors and numerical libraries may produce small numerical changes that affect the ordering of close configurations.

## Evidence and interpretation

1. The [initial protocol](PROTOCOL.md) was recorded and hashed after the data audit and before training. The [search extension](ADDENDA.md) uses development cycles only. [Post-lock diagnostics](ADDITIONAL.md) leave the rule unchanged.
2. Folds 2–4 form the development set D. C calibrates the operating threshold, I assesses interpolation and T assesses transfer across the longest pause. Cycle 105 is assigned entirely to T. All records sharing a cycle number stay together, even across a counter reset.
3. [The lock file](results/freeze.json) contains model specifications, epochs, thresholds and file hashes. Test inference runs only after this file has been written. Load serialised joblib models only from trusted sources.
4. [Row scores](results/predictions.csv) cover the full dataset. Scores for D in that file are in-sample. Use `dev_predictions.csv.gz` for held-out development predictions. Thresholds apply with a greater-than-or-equal comparison. LRX denotes LR+. When no alarm occurs the CSV stores precision as zero and the reports display a dash. The field at2 is a descriptive ROC statistic for FPR up to 2%. No test-derived threshold is deployed.
5. [Metrics](results/metrics.csv), [threshold sensitivity](results/thresholds.csv) and [paired intervals](results/paired.csv) are separate for each partition. Positive records within a cycle are dependent. Runs of consecutive labels need not correspond to distinct physical failures.

## Implementation

`src/core.py` implements data handling, transformations and fitting. `develop.py`, `search.py` and `refine.py` compare candidates. `freeze.py` writes validation checkpoints and refitted ensembles. `assess.py` scores the frozen rules, `diagnose.py` examines signal shifts and `check.py` independently reconstructs results. `tables.py` and `figures.py` share one evidence base across both languages. Separate report sources, common equations and references are in `report/`. PyTorch weights, scikit-learn models and fitted transforms are in `results/weights/`.

The unmodified [Computer Modern Unicode 0.7.0](https://downloads.sourceforge.net/project/cm-unicode/cm-unicode/0.7.0/cm-unicode-0.7.0-ttf.tar.xz) plot font is supplied under the [SIL Open Font License 1.1](report/fonts/OFL.txt). The [UR3 CobotOps data](data/README.md) are licensed under CC BY 4.0.

[Verification record](VERIFICATION.md) · Before rerunning, use `shasum -a 256 -c SHA256SUMS` to verify the delivered files. Timings change on subsequent training runs.
