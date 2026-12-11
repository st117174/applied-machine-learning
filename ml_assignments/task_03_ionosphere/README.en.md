# Saint Petersburg State University (SPbU) · Complex autocorrelations of ionospheric radar returns

Machine Learning in Mechanics. Assignment 3, variant 25. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

Two principal components retain 41.0% of standardised variance across 20 grouped splits. The third axis has the largest fraction of variation associated with the class contrast (0.308).

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem3-variant-25)

## Reproducing the study

The study was tested with Python 3.12.14, Make and Tectonic 0.17.0. The first run downloads the Python dependencies and TeX bundle. Run these commands from the assignment directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Run `make check PYTHON=python` to check the saved results. Run `make reports PYTHON=python` to rebuild both reports without training. The top-level `report.pdf` is a copy of the Russian report.

The [UCI data](data/README.md) are included. Separate routines in src/experiment.py perform held-out reconstruction and descriptive clustering of all 351 records. Indices in splits.csv start at zero. The loadings.csv file lists direction coefficients, factor loadings and noise variances. Comparison with labels is the last step.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)
