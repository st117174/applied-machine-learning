# Saint Petersburg State University (SPbU) · Verification of laminar pipe flow

Introductory assignment 0, Machine Learning in Mechanics. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

In steady, fully developed laminar flow through a circular pipe, the centreline speed is twice the cross-sectional mean. This gives a direct check on the Barba Group teaching example. Doubling density while holding mean speed and kinematic viscosity fixed should preserve the centreline speed. The original notebook instead returns 0.5216 m/s, down from 1.0432 m/s.

A second calculation measures volume flow rate, the volume of fluid crossing the pipe section per second. It integrates the speed over concentric rings using the trapezoidal rule and compares the result with section area times mean speed. Relative error falls from 6.25% with four radial intervals to 0.024414% with 64, a fourfold reduction at each doubling. This measures the integration error for a known profile. Estimating the error of the spatial OpenFOAM solution would require a separate flow simulation.

[Assignment record](TASK_00.md) · [English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf)

## Reproducing the calculation

From the assignment directory, run:

```sh
make reproduce
```

The project uses Python, Make and Git, with Tectonic to build the PDFs. The verified versions were Python 3.14.3 and Tectonic 0.17.0. The calculation uses only Python’s standard library. The full run fetches the specified version of the upstream notebook from GitHub. On its first run Tectonic downloads its TeX files and fonts.

| Command | Output or check |
|---|---|
| `make audit` | Verifies the source notebook's SHA-256 checksum and calculates the speed at two densities. Writes `results/audit.json`. |
| `make experiment` | Computes the exact flow rate and its approximations on five radial grids. Writes `results/reference.json` and `results/convergence.csv`. |
| `make test` | Checks centreline and wall speeds, the pressure–velocity relation, flow rate and input validity. |
| `make reports` | Generates the tables and both PDFs from the saved numerical results. |
| `make reproduce` | Runs the tests, audits the notebook, calculates flow rates and builds the reports. |

For an offline audit, pass a local repository containing the specified revision to `python3 scripts/audit.py --source /path/to/pipe_verification`. Field names in the [configuration](configs/pipe.json) give the units for each physical parameter. The [checklist](CHECKLIST.md) links the assignment requirements to the relevant files.
