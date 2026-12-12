# SPbU · Machine Learning in Mechanics · Solar flares

Boda Aleksandr (Sándor) · Group 23.Б12-мм · st117174

[Assignment 1, variant 25](https://ckpeiika.github.io/pages/ml-assignments.html#variant-25) · [English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf) · [Русское описание](README.ru.md)

## Objective and findings

Ten categorical descriptors of a solar active region are used to estimate the mean number of C-class flares it will produce in the next 24 hours. An estimate of 0.3 corresponds to about three events per ten comparable observations. The analysis evaluates predictions without rounding.

The forecast is linear in its coefficients. Each feature indicates a category or a combination of categories. For example, a shared indicator allows the model to estimate the contribution of a large longitudinal extent from class E while all class F observations are held out. The transfer test examines this assumption. Coefficient constraints guarantee a positive forecast without clipping.

The selection criterion is root mean squared error (RMSE), in flares per region per day. Lower values indicate smaller errors under this criterion. The constant baseline predicts the training mean. The previous Elastic Net model penalises both the absolute values and the squares of the coefficients.

| Sample | Records | Mean RMSE | Previous Elastic Net RMSE | New model RMSE |
|---|---:|---:|---:|---:|
| Outer validation folds | 796 | 0.82312 | 0.76744 | 0.75617 |
| Unseen profiles in familiar classes | 227 | 0.75809 | 0.71495 | 0.71450 |
| Class F | 43 | 1.35452 | 1.27682 | 1.23852 |
| Earlier observations from 1969 | 252 | 0.45182 | 0.56744 | 0.56110 |

On familiar classes, the difference from the previous model is only 0.00045. Resampling whole profiles gives an interval for the difference that includes zero. Ridge regression with all pairwise products achieves a lower RMSE of 0.69570, but 11 of its 227 predictions are negative. The test results were excluded from model selection.

On class F, mean signed error moved from −0.416 to +0.027, while mean absolute error increased from 0.927 to 0.986. On the 1969 sample the constant training mean has lower RMSE than either fitted model. The results do not support transferring the fitted coefficients unchanged to a different period.

## Data and evaluation

The main sample is `flare.data2` from 1978 in the [UCI Solar Flare dataset](https://doi.org/10.24432/C5530G). All three future counts are excluded from the predictors. The [data notes](data/README.md) document provenance, the CC BY 4.0 licence, file checksums and data quality.

A profile is a combination of ten input codes. All rows of a profile stay together during splitting and validation. Of the 44 test profiles in familiar classes, 14 have different observed counts across records. Variation within profiles accounts for 77.3% of the new model's squared error on this test. Individual dates and region identifiers are unavailable. Grouping by profile cannot guarantee independence between physical regions.

The [study protocol](PROTOCOL.md) describes the three successive experiments. Training compares 48 configurations of the nonnegative model. The selected design uses interactions, Poisson loss and a quadratic penalty of strength 1. The loss targets the conditional mean without assuming that variance equals the mean. Selection is repeated inside each of 15 outer folds. The three forecasts per row are treated as dependent.

Results for both 1978 tests were known from earlier work. For a separate transfer test, 71 rows in `flare.data1` with profiles present anywhere in 1978 were excluded. The initial evaluation saved forecasts before reading the 1969 outcomes. After feature transformation, 109 of the remaining 252 rows have vectors absent from training. Scores for this subset are an additional diagnostic that did not affect the model.

## Reproduction

Run the following commands in this directory. The study used Python 3.12.14, Make and Tectonic 0.17.0. The first run requires internet access to install the libraries and fetch TeX packages and New Computer Modern fonts. All input data are included.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

| Command | Purpose |
|---|---|
| `make train PYTHON=python` | Fit all models from scratch, compare forecasts and compute error intervals |
| `make check PYTHON=python` | Test the implementation, verify partitions and recompute predictions and metrics from saved fits |
| `make reports PYTHON=python` | Regenerate tables, figures and both reports from saved results without training |

The following example uses the field order in the [UCI codebook](data/flare.names) and returns 0.075787 flares per day. Use `--previous` for the previous Elastic Net or `--original` for the initial additive fit.

```sh
python src/predict.py H A X 1 3 1 1 1 1 1
```

## Research materials

- [Settings](config/counts.json), [initial grid](config/experiment.json), [dependencies](requirements.txt) and [assignment checklist](CHECKLIST.md).
- [Model](src/count_model.py), [training](src/train_counts.py), [evaluation](src/score_counts.py), [profile audit](src/profile_audit.py) and [tests](tests).
- [Run parameters and checksums](results/count_selection.json), [fitted model](results/count.joblib), [coefficients](results/count_coefficients.csv) and [stability analysis](results/count_stability.csv).
- [Fold assignments](results/count_folds.csv), [search results](results/count_search.csv), [choices by outer fold](results/count_choices.csv) and [archive split](results/archive_split.csv). In the search table `outer=-1` denotes selection on the entire training partition.
- [Predictions](results/count_predictions.csv), [metrics](results/count_metrics.csv), [paired intervals](results/count_intervals.csv), [feature overlap](results/count_support.csv) and [control models](results/metrics.csv). Residuals are observed minus predicted counts. Bias uses the opposite sign.
- [English source](reports/report_en.tex) and [Russian source](reports/report_ru.tex). The root [report.pdf](report.pdf) is a copy of the Russian report.
