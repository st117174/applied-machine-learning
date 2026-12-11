# Saint Petersburg State University (SPbU) · Laminar pipe flow verification

Machine Learning in Mechanics. Introductory assignment 0. Бода Александр Павлович, group 23.Б12-мм, st117174.

[Assignment record](TASK_00.md) covers the upstream project, scientific audit and reproduction instructions. The [English report](reports/report_en.pdf) and [Russian report](reports/report_ru.pdf) present the same measurements.

## Reproduction

Run `make reproduce` from this directory. The verified environment uses Python 3.14.3, Git, Make and Tectonic 0.17.0. The numerical project uses only the Python standard library. The audit fetches the pinned notebook revision from GitHub. Tectonic downloads the standard TeX bundle, including New Computer Modern, on first use. Repeated runs replace the generated results and reports.

| Command | Result |
|---|---|
| `make test` | Checks the profile, dimensional relations, quadrature, zero and reverse flow, and input domain |
| `make audit` | Verifies the pinned notebook SHA-256 and evaluates its formulas, writing `results/audit.json` |
| `make experiment` | Writes the reference values to `results/reference.json` and the refinement study to `results/convergence.csv` |
| `make reports` | Rebuilds the two language editions from the saved results |
| `make reproduce` | Runs all four stages |

With a local copy of the upstream repository, `python3 scripts/audit.py --source /path/to/pipe_verification` repeats the audit offline. Field names in `configs/pipe.json` specify the SI units. The radial coordinate measures distance from the axis. The mesh levels are deterministic.

The `reports/` directory contains separate LaTeX sources and PDFs. The `tests/` directory contains physical and numerical checks. The [checklist](CHECKLIST.md) maps each requirement to its evidence. The [assignment record](TASK_00.md) identifies the source revision and course materials.
