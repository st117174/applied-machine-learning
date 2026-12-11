# Saint Petersburg State University (SPbU) · Detecting grip loss in UR3 robot cycles

Machine Learning in Mechanics. Assignment 4, variant 24. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

On the last 48 cycles the perceptron ensemble detected 15 of 55 positive records with 26 false alarms. Logistic regression detected eight with 79 false alarms. Thresholds were fixed on separate validation cycles. This is contemporaneous detection.

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem4-variant-24)

## Reproducing the study

The study was tested with Python 3.12.14, Make and Tectonic 0.17.0. The first run downloads the Python dependencies and TeX bundle. Run these commands from the assignment directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Run `make check PYTHON=python` to check the saved results. Run `make reports PYTHON=python` to rebuild both reports without training. The top-level `report.pdf` is a copy of the Russian report.

The original [UCI spreadsheet](data/README.md) is included. See src/dataset.py for the split. The 34 best checkpoints in results/weights are linked by key to runs.csv and history.csv. Predictions in predictions.csv retain the original row order. Timings depend on CPU load.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)
