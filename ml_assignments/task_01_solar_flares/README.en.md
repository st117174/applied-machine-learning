# Saint Petersburg State University (SPbU) · Predicting C-class solar flare counts

Assignment 1, variant 25, Machine Learning in Mechanics. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

Given ten properties of an active solar region, the model predicts how many C-class flares it will produce in the following 24 hours. The corrected file `flare.data2` from the University of California, Irvine (UCI) Machine Learning Repository contains 1,066 observations but only 244 distinct combinations of predictor codes. Each combination stays within a single data partition. All observations of Zurich class F, a category describing the sunspot group, form a separate test of prediction for a previously unseen type of region.

In the original comparison, within the training set, each of five groups of profiles was predicted in turn by fitting to the other four. This cross-validation selected Elastic Net, a linear model whose penalty shrinks coefficients and can set some to zero. The selection criterion was root mean squared error (RMSE), which gives more weight to large misses and is measured in events per region per day. On familiar classes, test RMSE was **0.716** for Elastic Net and **0.758** for a baseline that always predicted the training mean. On class F, RMSE rose to **1.283** and predictions fell short by **0.471** flares on average. Individual dates and region identifiers are unavailable, so the results do not establish accuracy in future periods.

For additive Ridge regression, fitting the square root of the count reduced mean absolute error from 0.140 to 0.035 on the 196 familiar-class test cases with no flares. It increased the error from 1.417 to 1.648 on the 31 cases with flares. This breakdown uses observed outcomes only to interpret the errors.

[English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf) · [Course assignment](https://ckpeiika.github.io/pages/ml-assignments.html#variant-25)

## Reproducing the study

Use Python 3.12 (tested with 3.12.14), Make and Tectonic 0.17.0. From this directory, run:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

The data are included. Network access is required for the initial installation of the Python packages and TeX bundle. A full run fits the models, checks the results and builds both reports. To regenerate only the PDFs from saved results, run `make reports PYTHON=python`.

To check the saved model and obtain its prediction for the first observation, run:

```sh
make check PYTHON=python
python src/predict.py H A X 1 3 1 1 1 1 1
```

The result, `0.149767`, is an expected count per region per day. A predicted mean can be fractional and is left unrounded when scoring the model. The [UCI field dictionary](data/flare.names) specifies the order of the ten codes.

## Data, models and results

| Material | Contents |
|---|---|
| [Study protocol](PROTOCOL.md) and [checklist](CHECKLIST.md) | Hypotheses and selection rules fixed before fitting, with links to the required results |
| [Data](data/README.md) and [configuration](config/experiment.json) | Source, licence, candidate penalties and partition settings |
| [Data partitions](results/splits.csv) and [inner folds](results/nested_splits.csv) | Row assignments for repeatable validation. Data rows are numbered from 1 after the header. A fold number of −1 denotes a row reserved for a separate test. |
| [Model comparison](results/metrics.csv) and [parameter search](results/search.csv) | MAE is the average absolute error. RMSE is the root mean squared error. R² compares squared error with the error of predicting the mean of the set being scored. |
| [Model selection](results/selection.json), [fitted model](results/model.joblib), [coefficients](results/coefficients.csv) | Selected specification and the information needed to repeat a prediction |
| [Results](results), [code](src), [tests](tests), [reports](reports) | Row-level predictions, coefficient stability under repeated sampling of profiles, tables, figures and LaTeX sources |

The CSV column `bias` is the mean of prediction minus observation. Residual plots use observation minus prediction, so a positive residual indicates underprediction. Fractions in CSV files range from 0 to 1. The study follows the [linear regression lecture](https://ckpeiika.github.io/lectures/ml2026/lecture_2.pdf) and the [UCI dataset documentation](https://doi.org/10.24432/C5530G).

## Model refinement

Nested validation selected [Elastic Net with three interactions](results/refined.joblib). Prediction uses this fit by default. Pass `--original` to reproduce the original estimate. See the [search](results/refinement_grid.csv), [scores](results/refinement_metrics.csv) and [coefficient checks](results/refinement_stability.csv). Outer RMSE fell from 0.7593 to 0.7575, with a difference interval spanning zero. Reusing the test sets gave RMSE of 0.7150 in familiar classes and 1.2768 in F, where MAE rose from 0.911 to 0.927.
