# Saint Petersburg State University (SPbU) · Sparse reconstruction of Burgers velocity fields

Machine Learning in Mechanics. Assignment 5, variant 20. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

On 30 unseen trajectories with 102 observations each, mean field RMSE is 0.0840 for the convolutional network and 0.0992 for a single diffusion draw. Their mean finite difference residual norms are 0.4292 and 0.3095 respectively.

[Russian report](reports/report_ru.pdf) · [English report](reports/report_en.pdf) · [Assignment](https://ckpeiika.github.io/pages/ml-assignments.html#problem5-variant-20)

## Reproducing the study

The study was tested with Python 3.12.14, Make and Tectonic 0.17.0. The first run downloads the Python dependencies and TeX bundle. Run these commands from the assignment directory.

Both editions use the same [LaTeX style](reports/spbu.sty) based on GOST 7.32-2017. Each report has 17 A4 pages set in 12-point Computer Modern Unicode.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make reproduce PYTHON=python
```

Run `make check PYTHON=python` to check the saved results. Run `make reports PYTHON=python` to rebuild both reports without training. The top-level `report.pdf` is a copy of the Russian report.

The generator in src/fields.py creates 200 trajectories and their masks. The file results/fields.npz includes reference fields, split labels, masks and spatial refinement errors. In predictions.npz the first dimension indexes draws and the second covers cases 170–199. In errors.csv draw = −1 identifies the mean field. The check target regenerates all network predictions from the three checkpoints in results/weights.

[Study protocol](PROTOCOL.md) · [Requirements checklist](CHECKLIST.md) · [Results](results) · [Source code](src)

## Learned correction of a physical estimate

The [initial estimate](src/inverse.py) uses the sensors and the four known frequencies. At 102 observations its RMSE was 0.002092. A single DDPM draw reduced it to 0.000996 and CNN to 0.000880. Most of the gain over direct prediction comes from knowing the form of the initial condition. The same commands reproduce the [experiment](src/extension.py), [costs](results/correction_runs.csv) and [errors](results/correction_errors.csv). Verification hides all unobserved values and restores all three networks from checkpoints.
