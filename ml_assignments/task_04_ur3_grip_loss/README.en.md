# SPbU · Detecting grip loss in the UR3 manipulator

Faculty of Mathematics and Mechanics, Saint Petersburg State University. Machine Learning in Mechanics, assignment 4, variant 24. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

[English report](report_en.pdf) · [Russian report](report_ru.pdf) · [Русское описание](README.ru.md) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-24) · [Requirements and evidence](CHECKLIST.md)

## Study and findings

The detector uses 19 simultaneous sensor readings to identify a recorded loss of grip at the time of measurement. The input excludes timestamps, cycle IDs and the protective stop flag.

Network A relates joint currents and speeds to gripper state. Network B describes motion and motor load. Each network averages five independently initialised fits. Validation on separate cycles selected equal weights for A and B in both experiments. The primary threshold allows false alarms on at most 2% of negative calibration records. A broader review at a 5% calibration limit includes the primary alarms. Both limits are study assumptions.

| Evaluation | Positive records detected | Missed | False alarms | Positive cycles detected | Negative cycles flagged |
|---|---:|---:|---:|---:|---:|
| Unseen morning cycles I | 10 of 27 | 17 | 9 | 5 of 5 | 5 of 16 |
| Transfer to the later session T | 18 of 113 | 95 | 10 | 18 of 29 | 8 of 108 |
| Last 48 cycles L after refitting | 10 of 55 | 45 | 17 | 7 of 12 | 10 of 36 |
| Same L, broader review | 18 of 55 | 37 | 46 | 10 of 12 | 19 of 36 |

Tests I and T use models trained on 61 morning cycles. A separate experiment added 70 labelled cycles from the later session for training and 19 for calibration. The remaining 48 cycles form L, a subset of T. Counts for T and L overlap. A cycle counts as detected only if an alarm coincides with a positive label on the same record.

On L, average precision (AP), which measures ranking across thresholds, rose from 0.206 to 0.292 after the update. The paired 95% resampling interval for the increase was 0.021 to 0.160. The difference in AP between the updated combination and B had an interval of −0.016 to 0.025. A consistent improvement over B remains unproven. On the full transfer test T, gradient boosting identified 21 positive records with 8 false alarms, outperforming the combination on both counts.

The stricter 0.5% limit yielded 10 detections with three false alarms on L. This observation on the test data did not change the primary threshold. The same day of observations from one robot was used in earlier experiments. Independent confirmation requires measurements from a new shift.

## Reproduction

Run the commands from this assignment directory. The tested environment used CPython 3.14.3 on macOS arm64, one CPU thread on an Apple M3 and [Tectonic 0.17.0](https://tectonic-typesetting.github.io/) on PATH. The first compilation may download TeX packages. The [UCI archive, variable descriptions and licence](data/README.md) are included.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

| Command | Purpose |
|---|---|
| `python run.py` | Reproduce the full analysis from the original spreadsheet through verification and both PDFs |
| `python run.py train` | Fit and evaluate models, including both two-network experiments |
| `python run.py check` | Restore models and verify predictions, thresholds, partitions and metrics without refitting |
| `python run.py report` | Rebuild figures, tables and both reports from saved results |
| `python src/detect.py readings.csv scores.csv` | Score unlabelled observations with the updated networks |

Supply the 19 columns listed as inputs in the [data dictionary](data/README.md), retaining their original scale. Output rows follow input order. The file contains the number of missing readings (`missing`), component scores (`A`, `B`), their mean (`Mix`) and two nested flags (`alarm`, `review`). Add `--stage early` for the morning detector. The command refuses to overwrite an existing output file. Load serialised objects only from a trusted copy of the project.

## Research materials

- [Initial protocol](PROTOCOL.md), [amendments](ADDENDA.md), [supplementary diagnostics](ADDITIONAL.md) and [combination protocol](INTEGRATION.md). Early screening uses the same fold in D for stopping and scoring. The subsequent combination experiment separates those roles.
- [Main metrics](results/ensemble/metrics.csv), [record-level predictions](results/ensemble/predictions.csv), [paired intervals](results/ensemble/paired.csv), [settings and thresholds](results/ensemble/freeze.json), [weights](results/ensemble/weights/) and [partitions](results/ensemble/split.csv) are in `results/ensemble/`. The stages `early`, `recalibrated` and `updated` mean the original fit, threshold-only update and full refit. Select `model=Mix` and `budget=0.02` for the primary results.
- [Initial experiments](results/metrics.csv) and [screening logs](results/fits.csv) are in the parent directory. The initial MLP used a different stopping procedure, so its predictions differ from those of A in the final comparison.
- [LaTeX sources](report/) · [Programs](src/) · [Reproduction checks](VERIFICATION.md). The file [report.pdf](report.pdf) is identical to the Russian report. A full run replaces derived files. The checksums describe the distributed copy.
