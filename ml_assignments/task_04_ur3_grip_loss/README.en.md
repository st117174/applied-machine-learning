# SPbU · Detecting grip loss in the UR3 manipulator

Faculty of Mathematics and Mechanics, Saint Petersburg State University. Machine Learning in Mechanics, assignment 4, variant 24. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

[English report](report_en.pdf) · [Russian report](report_ru.pdf) · [Русское описание](README.ru.md) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-24) · [Requirements and evidence](CHECKLIST.md)

## Detecting grip loss

The detector uses 19 simultaneous sensor readings to identify a recorded loss of grip at the time of measurement. The inputs exclude timestamps, cycle IDs and the protective stop flag. Network A relates joint currents and speeds to gripper state. Network B describes motion and motor load. Each network averages five independently initialised fits. Validation on separate cycles selected equal weights for A and B in both experiments.

**The strict setting now defines the primary alarm.** The threshold allows false alarms on at most 0.5% of negative calibration records. For the updated networks this corresponds to a mean score of 0.4211085215210915. The original 2% limit remains available for comparison. The broader review at 5% includes every primary alarm.

## Threshold selection

For manual inspection, one correct alarm suffices to identify a run. A run consists of consecutive positive records in the same cycle, with gaps of at most two seconds. We compared limits of 0.5%, 1% and 2% and chose the one with the fewest false alarms that still identified every cycle and run detected at the original 2% limit.

On the extended calibration set of 40 cycles, all three settings detected all eight positive cycles and all nine runs. Tightening the limit from 2% to 0.5% reduced false alarms from 21 to 5 and correct alarms from 12 to 11. In one run the first correct alarm came 1.004 seconds later. When we excluded each cycle in turn from threshold estimation and scored it separately, false alarms fell from 23 to 6 with the same run coverage. The strict setting flagged 6 of 1,088 negative records (0.55%). The calibration limit does not guarantee the same rate on new cycles.

## Test results

| Evaluation and limit | Positive records detected | Missed | False alarms | Positive cycles detected | Negative cycles flagged |
|---|---:|---:|---:|---:|---:|
| Unseen morning cycles I, 0.5% | 6 of 27 | 21 | 2 | 4 of 5 | 1 of 16 |
| Transfer to the later session T, 0.5% | 3 of 113 | 110 | 0 | 3 of 29 | 0 of 108 |
| Last 48 cycles L after refitting, **0.5%** | **10 of 55** | **45** | **3** | **7 of 12** | **2 of 36** |
| Same L, original 2% limit | 10 of 55 | 45 | 17 | 7 of 12 | 10 of 36 |
| Same L, broader review at 5% | 18 of 55 | 37 | 46 | 10 of 12 | 19 of 36 |

Tests I and T use models trained on 61 morning cycles. A separate experiment added 70 labelled cycles from the later session for training and 19 for calibration. The remaining 48 cycles form L, a subset of T. Counts for T and L overlap.

On L the strict setting identified the same ten positive records with 14 fewer false alarms than the 2% setting. Precision rose from 37.0% to 76.9% while record-level recall remained at 18.2%. When the morning detector was applied directly to T, the stricter limit reduced false alarms from 10 to zero but also reduced detections from 18 to 3.

Average precision (AP) measures how well the scores rank records across thresholds. After refitting, AP on L rose from 0.206 to 0.292. The paired 95% interval obtained by resampling whole cycles ranged from 0.021 to 0.160 for the gain. For the difference in AP between the updated combination and B, the interval of −0.016 to 0.025 includes zero. A consistent advantage over B remains unproven. Changing the alarm threshold alone leaves AP unchanged.

The numerical thresholds were calibrated before testing. We reconsidered which one to use for the primary alarm after the first analysis of test outcomes. Assessing that choice independently requires observations from a new shift.

## Changes over one and two sampling steps

A [supplementary experiment](TEMPORAL.md) added the change in each of the 19 signals since the preceding record to both networks. The second variant also included changes since the record two steps earlier. All steps had to lie within a continuous cycle, with gaps of at most two seconds. Training medians replaced unavailable differences. We refitted the networks using the original settings and epoch counts, then recalibrated each variant at the same 0.5% limit.

On the final 48 cycles L, average precision rose from 0.292 with current readings alone to 0.352 with one step and 0.355 with both steps. The three variants identified 10, 12 and 12 of 55 positive records with 3, 2 and 6 false alarms, respectively. Both variants with differences detected 9 of 12 positive cycles and 10 of 21 runs. When the morning model was applied directly to T, using both steps increased detections from 3 to 7 of 113 with zero false alarms. Transfer remained limited. As these observations were used in previous comparisons, independent evaluation requires a new shift.

[Metrics and paired intervals for AP gains](results/temporal/metrics.csv) · [Calibration](results/temporal/calibration.csv) · [Predictions by record](results/temporal/predictions.csv.gz) · [Weights and preprocessing](results/temporal/weights/). The `lag` column gives the maximum number of steps. A value of 0 denotes the original model, which remains the one applied by `src/detect.py` to individual records.

## Reproduction

Run the commands from this assignment directory. The tested environment used CPython 3.14.3 on macOS arm64, one CPU thread on an Apple M3 and [Tectonic 0.17.0](https://tectonic-typesetting.github.io/) on PATH. The first compilation may download TeX packages. The [UCI archive, variable descriptions and licence](data/README.md) are included.

Both editions use the same [LaTeX style](report/spbu.sty) based on GOST 7.32-2017. Each report has 18 A4 pages set in 12-point Computer Modern Unicode.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

| Command | Purpose |
|---|---|
| `python run.py` | Reproduce the full analysis from the original spreadsheet through verification and both PDFs |
| `python run.py train` | Fit and evaluate models, including the comparison with one- and two-step differences |
| `python run.py evaluate` | Re-evaluate the saved models, verify the threshold choice and rebuild both reports without refitting |
| `python run.py temporal` | Train only the 40 networks with differences, compare them with the saved model and verify the results without rebuilding the PDFs |
| `python run.py check` | Restore models and verify predictions, thresholds, partitions and metrics without refitting |
| `python run.py report` | Rebuild figures, tables and both reports from saved results |
| `python src/detect.py readings.csv scores.csv` | Score unlabelled observations with the updated networks |

Supply the 19 columns listed as inputs in the [data dictionary](data/README.md), retaining their original scale. Output rows follow input order. The file contains the number of missing readings (`missing`), component scores (`A`, `B`), their mean (`Mix`) and two nested flags for the primary alarm (`alarm`, 0.5% limit) and broader review (`review`, 5% limit). The program uses the full-precision thresholds in `freeze.json`. Add `--stage early` for the morning detector. The command refuses to overwrite an existing output file. Load serialised objects only from a trusted copy of the project.

## Research materials

- [Revised alarm policy](OPERATING_POINT.md), [calibration results](results/ensemble/calibration.csv) and [thresholds with each cycle held out](results/ensemble/cycle_cutoffs.csv). The revision to item 5 is documented separately from the original combination protocol.
- [Initial protocol](PROTOCOL.md), [amendments](ADDENDA.md), [supplementary diagnostics](ADDITIONAL.md) and [combination protocol](INTEGRATION.md). Early screening uses the same fold in D for stopping and scoring. The subsequent combination experiment separates those roles.
- [Main metrics](results/ensemble/metrics.csv), [record-level predictions](results/ensemble/predictions.csv), [paired intervals](results/ensemble/paired.csv), [settings and thresholds](results/ensemble/freeze.json), [weights](results/ensemble/weights/) and [partitions](results/ensemble/split.csv) are in `results/ensemble/`. The stages `early`, `recalibrated` and `updated` mean the original fit, threshold-only update and full refit. Select `model=Mix` and `budget=0.005` (`primary=True`) for the primary results.
- [Initial experiments](results/metrics.csv) and [screening logs](results/fits.csv) are in the parent directory. The initial MLP used a different stopping procedure, so its predictions differ from those of A in the final comparison.
- [LaTeX sources](report/) · [Programs](src/) · [Reproduction checks](VERIFICATION.md). The file [report.pdf](report.pdf) is identical to the Russian report. A full run replaces derived files. The checksums describe the distributed copy.
