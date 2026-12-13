# Saint Petersburg State University (SPbU) · Classifying simulated MAGIC air showers

Machine Learning in Mechanics. Assignment 2, variant 24. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

The study compares an angular cut, nine image descriptors excluding orientation and all ten features. Histogram-based gradient boosting had the highest mean gamma recall at no more than 5% background acceptance across four training folds. The full search was repeated on identical folds without the angle.

Thresholds were fixed on a separate validation sample. On 3,805 test events, the full model retained 60.32% of the signal at 5.08% background acceptance. The corresponding figures were 45.16% and 6.73% without orientation, and 28.37% and 3.74% with the angle alone. The acceptance constraint applies to validation. A change of camera configuration would require a separate evaluation.

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem2-variant-24)

## Reproducing the study

The study was tested with Python 3.12.14, Make and Tectonic 0.17.0. The first run downloads the Python dependencies and TeX bundle. Run these commands from the assignment directory.

Both editions use the same [LaTeX style](reports/spbu.sty) based on GOST 7.32-2017. Each report has 18 A4 pages set in 12-point Computer Modern Unicode.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Run `make check PYTHON=python` to check the saved results. Run `make reports PYTHON=python` to rebuild both reports without training. The top-level `report.pdf` is a copy of the Russian report.

## Data and numerical checks

The [UCI files](data/README.md) are included. Row identifiers start at one. The fold scores for every parameter setting are in `results/search.csv`. The eight trained classifiers are in `results/models.joblib`. Scores come from `decision_function` when available and otherwise from the gamma class probability. The angular score is the negative angle in degrees. Events at or above the threshold in `results/thresholds.csv` are accepted.

The file `results/predictions.csv` stores test scores. The four confusion counts, performance measures and curve areas are in `results/metrics.csv`. The precision–recall results include both trapezoidal area and stepwise average precision. The forest replicates and boosting stages are in `results/seeds.csv` and `results/stages.csv`.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)

## Image geometry

[Four-fold results](results/geometry_cv.csv) and [validation metrics](results/geometry_metrics.csv) supplement the primary experiment. With 67 false alarms among 1,343 background events, validation recall rose from 45.94 to 47.61% without the angle and from 60.30 to 65.25% with it. The additional models have no test scores. The [pipelines](results/geometry.joblib) use keys (9, 4) and (10, 6) for the selected fits. Apply each threshold to the class 1 probability.
