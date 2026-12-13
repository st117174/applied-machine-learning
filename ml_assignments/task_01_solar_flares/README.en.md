# SPbU · Machine Learning in Mechanics · Solar flares

Boda Aleksandr (Sándor) · Group 23.Б12-мм · st117174

[Assignment 1, variant 25](https://ckpeiika.github.io/pages/ml-assignments.html#variant-25) · [English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf) · [Русское описание](README.ru.md)

## Forecast

The model uses ten categorical descriptors of a solar active region to predict the number of C-class flares it will produce in the following 24 hours. It estimates the probability of at least one event and the mean number of additional events separately. A record with four events contributes 1 and 3. A record without events contributes two zeros. Adding the two predictions gives the expected count per record. Predictions are scored without rounding.

Both terms are linear in their coefficients. The occurrence model uses binary features with all pairwise products. The additional count model uses group morphology, unchanged activity and their interactions. Constraints keep probabilities between zero and one and counts nonnegative. An alternative weighted regression predicts the count directly, giving less weight to classes with high variance during fitting.

## Results on matched records

The selection criterion is root mean squared error (RMSE), in flares per region per day. Each row has equal weight during evaluation. Lower values indicate smaller errors. The prior model is the previously published linear regression with Poisson loss.

| Sample | Records | Training mean | Prior model | Sum | Weighted sum | Weighted direct |
|---|---:|---:|---:|---:|---:|---:|
| Outer validation folds | 796 | 0.82312 | 0.75617 | 0.75583 | 0.75665 | 0.76258 |
| Known classes | 227 | 0.75809 | 0.71450 | 0.71786 | 0.71569 | 0.70270 |
| Class F | 43 | 1.35452 | 1.23852 | 1.23132 | 1.22637 | 1.22408 |
| 1969 archive | 252 | 0.45182 | 0.56110 | 0.53244 | 0.53428 | 0.57846 |

The outer training folds selected the unweighted sum. Its RMSE differs from the prior model by −0.00034. The interval for that difference under profile resampling includes zero. On known classes the chosen sum increased test RMSE by 0.00336. Weighted direct regression reduced it by 0.01180 and reduced mean absolute error (MAE) from 0.3357 to 0.3257. Its advantage did not persist in the outer folds or the 1969 archive. The Ridge control achieved test RMSE of 0.69570 but produced 11 negative predictions in 227 records.

On the test of known classes the probabilities sum to 30.79 against 31 records with events. The forecast for additional events totals 19.63 against 25 observed. The total forecast is 50.42 for 56 actual flares, compared with 45.59 for the prior model. Agreement in aggregate does not imply accurate forecasts for individual regions.

## Data and model selection

The main file from [UCI Solar Flare](https://doi.org/10.24432/C5530G) is `flare.data2` from 1978. All three future counts are excluded from the inputs. A profile is a combination of the ten input codes. All rows of a profile stay together during splitting and validation. Fourteen of 44 test profiles have different observed counts across records. Within-profile variation accounts for 76.6% of the selected model's squared error on this test. Dates and region identifiers are unavailable for individual records. The [data notes](data/README.md) cover sources, the CC BY 4.0 licence, checksums and data quality.

The primary experiment reserves every class F record for transfer and 44 of the remaining 216 profiles for the known-class test. Training uses three five-fold partitions of whole profiles. Within each outer training partition the search compares 2,304 pairs of settings. The subsequent comparison between procedures uses the same outer folds, limiting the independence of this evaluation. Earlier test scores were known. The search uses neither test outcomes nor the [published forecasts](reference/README.md). Evaluation on 1969 data measures transfer backwards in time.

## Limits on prediction in the 1978 data

The ten codes form 244 profiles across 1,066 records. Counts vary within 74 profiles that together account for 709 records. Records 142, 151 and 649, for instance, have identical predictors but counts of 0, 0 and 6. The best common forecast under squared error is 2. Even this value leaves a sum of squared errors of 24.

Replacing each count with its observed profile mean gives an RMSE of 0.58891 and a coefficient of determination (R²) of 0.50305. These are sample bounds for deterministic functions of the ten codes. They use the outcomes of the records being scored. Means for new profiles are unknown. Neither training nor inference uses these full-sample means. Section 1.2 derives the bounds. The conclusion reports the error decomposition.

## Additional comparison on all 1,066 records

This analysis includes class F and the original test records. Five repeated five-fold partitions give five forecasts per record, each made with the entire profile excluded from training. Pooling 5,330 forecasts provides matched comparisons. The original 227-record test retains its separate role.

- Averaging the two-component sum and nonnegative ridge reduced RMSE from 0.76451 for ridge alone to 0.76304. The interval for the difference under profile resampling ran from −0.00521 to 0.00228. The gain was sensitive to the mix of profiles.
- The linear model fitted with Poisson loss had an MAE of 0.4006, compared with 0.4194 for nonnegative ridge. MAE fell from 0.2535 to 0.2264 for zero counts and rose from 1.2250 to 1.2470 for positive counts.
- Within-profile variation accounted for 59.34% of the squared error of nonnegative ridge. Distinguishing records with identical codes requires additional information about each region. These data cannot establish whether a history of C-class flares or magnetic field measurements would improve forecasts.

[Design notes in Russian](VALIDATION.md) · [Counts by profile](results/profile_counts.csv) · [Sample bounds](results/profile_noise.csv) · [Row-level forecasts](results/validation_predictions.csv) · [Inner tuning](results/validation_search.csv) · [Pooled scores and intervals](results/validation_metrics.csv) · [Scores by repeat](results/validation_repeats.csv)

## Information from past activity

The [UCI field dictionary](data/flare.names) gives no region identifier or observation date for individual records. Adjacent rows may refer to different regions, so they cannot be used to calculate changes over one or two periods. Field 6 summarises flare activity relative to M1 in the preceding 24 hours. Fields 4 and 5 describe changes in activity and region development over unspecified intervals.

Across 15 outer folds of the 796 training records, RMSE was 0.75583 with all inputs, 0.75773 without field 6 and 0.76226 without fields 4–6. Both 95% intervals for the paired differences included zero when entire profiles were resampled. The data do not establish a consistent gain from the available codes. The value of consecutive observations of the same region remains unknown.

[Study design in Russian](HISTORY.md) · [Per-record forecasts](results/history_predictions.csv) · [Selected settings](results/history_choices.csv) · [Errors and intervals](results/history_metrics.csv)

## Reproduction

Run the following commands in this directory. The study used Python 3.12.14, Make and Tectonic 0.17.0. The data and fitted models are included. Internet access is needed to install dependencies and fetch TeX packages and Computer Modern Unicode fonts on first use.

Both editions use the same [LaTeX style](reports/spbu.sty) based on GOST 7.32-2017. Each report has 18 A4 pages set in 12-point Computer Modern Unicode.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

| Command | Purpose |
|---|---|
| `make train PYTHON=python` | Fit all models from scratch, evaluate predictions and calculate intervals |
| `make validation PYTHON=python` | Repeat only the additional comparison on the 1978 sample |
| `make history PYTHON=python` | Compare forecasts with and without activity information on the original outer folds |
| `make check PYTHON=python` | Verify partitions, numerical solutions, predictions and scores |
| `make reports PYTHON=python` | Build both reports from saved results without fitting |

The example follows the input order in the [UCI codebook](data/flare.names). The first command returns 0.102049 flares to six decimal places and shows both terms. The second returns 0.089984 from the weighted direct regression. Use `--method weighted` to inspect the weighted sum.

```sh
python src/predict.py H A X 1 3 1 1 1 1 1 --details
python src/predict.py H A X 1 3 1 1 1 1 1 --method direct
```

## Research materials

- [Protocol](PROTOCOL.md), [variance experiment](VARIANCE.md), [assignment checklist](CHECKLIST.md), [settings](config) and [dependencies](requirements.txt).
- [Model](src/components.py), [selection](src/train.py), [weighted procedures](src/weighted.py), [controls](src/controls.py) and [tests](tests).
- [Fitted sum](results/model.joblib), [weighted fits](results/weighted.joblib), [selected settings](results/fit.json) and [comparison of procedures](results/weighted_fit.json). The value `outer=-1` in the search tables denotes the full training partition.
- [Main scores](results/metrics.csv) and [weighted comparison](results/comparison.csv). In the first table `direct` denotes the unweighted direct fit over six designs. In the second table and the command line it denotes the extended search over eight designs with tuned weights. The label `prior` refers to the previous publication and `original` to the new unweighted sum.
- [Error components](results/components.csv), [event totals](results/totals.csv), [errors by count](results/by_count.csv), [intervals for the sum](results/intervals.csv) and [direct forecast intervals](results/direct_intervals.csv). Residuals are observed minus predicted counts. Bias uses the opposite sign.
- [English source](reports/report_en.tex) and [Russian source](reports/report_ru.tex). The root [report.pdf](report.pdf) is a copy of the Russian report.
