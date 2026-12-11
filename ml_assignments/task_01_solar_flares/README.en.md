# Saint Petersburg State University (SPbU) · Predicting C-class solar flare counts

Boda Aleksandr (Sándor) · Group 23.Б12-мм · st117174. Machine Learning in Mechanics. Assignment 1, variant 25.

[English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf) · [Course assignment](https://ckpeiika.github.io/pages/ml-assignments.html#variant-25)

Ten categorical properties of an active region are used to predict its next-day C-class flare count. The analysis uses the corrected UCI file `flare.data2`. Grouped cross-validation selected additive Elastic Net. Its ordinary test RMSE was 0.716 and its RMSE on the excluded Zurich class F was 1.283. Grouping by predictor profile keeps repeated states together. The source provides neither individual dates nor region identifiers.

## Reproduction

Use Python 3.12 (tested with 3.12.14), Make and Tectonic 0.17.0 on PATH. From this directory:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Data are included. Network access is required for initial package installation and for the standard TeX bundle on the first Tectonic run. The command starts with the raw observations, trains and checks the models, and produces both reports. Training uses one numerical thread and fixed random seeds. To rebuild both reports from saved results:

```sh
make reports PYTHON=python
```

To check the saved model and obtain a prediction for the first observation:

```sh
make check PYTHON=python
python src/predict.py H A X 1 3 1 1 1 1 1
```

The output is an expected C-class count per region per 24 hours. Input order follows the original UCI dictionary.

## Contents

| Path | Contents |
|---|---|
| [PROTOCOL.md](PROTOCOL.md), [CHECKLIST.md](CHECKLIST.md) | Prespecified hypotheses and analysis decisions, requirement-to-result mapping |
| [data](data/README.md), [config](config/experiment.json) | Original data, UCI dictionary, licence and tuning grid |
| [src](src), [tests](tests) | Data reading, splitting, estimators, experiment, scientific checks and reporting |
| [results/metrics.csv](results/metrics.csv), [results/search.csv](results/search.csv) | MAE, RMSE, R², fraction negative, bias, candidate grid and fold-wise errors |
| [results/splits.csv](results/splits.csv), [results/nested_splits.csv](results/nested_splits.csv) | Row-level holdout and fold assignments, including nested validation. Data rows are numbered from 1 after the header; −1 denotes a row outside CV |
| [results/selection.json](results/selection.json), [results/model.joblib](results/model.joblib), [results/coefficients.csv](results/coefficients.csv) | Frozen selection, fitted pipeline and coefficients in original units |
| [results](results), [reports](reports) | Row-level predictions, bootstrap and hypothesis results, dispersion diagnostics, verification log, LaTeX sources, tables and vector graphics |

In the CSV files, `bias` is the mean of ŷ−y. Diagnostic residuals use y−ŷ. Fractions use the range 0 to 1. Out-of-fold metrics weight observations equally. Methods and source data follow the [linear regression lecture](https://ckpeiika.github.io/lectures/ml2026/lecture_2.pdf) and the [UCI documentation](https://doi.org/10.24432/C5530G).
