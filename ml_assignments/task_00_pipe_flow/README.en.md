# Saint Petersburg State University (SPbU) · Velocity and flow rate in a circular pipe

Introductory assignment 0, Machine Learning in Mechanics. Boda Aleksandr (Sándor), group 23.Б12-мм, st117174.

[Assignment record in Russian](TASK_00.md) · [English report](reports/report_en.pdf) · [Russian report](reports/report_ru.pdf)

## Findings

The [Pipe Flow Verification](https://github.com/barbagroup/pipe_verification/tree/6195ce82ef12ab13d80d3d094b533f4a4c8100ef) notebook uses the Reynolds number to calculate centreline velocity. This dimensionless quantity compares inertia with viscous forces. The notebook includes an extra factor of density in the expression. Raising the density from 1 to 2 kg/m³ reduces the calculated velocity from 1.0432 to 0.5216 m/s. At fixed mean velocity and kinematic viscosity the exact value remains 1.0432 m/s.

A separate calculation integrates the prescribed velocity over the pipe cross-section. The notebook specifies a mean speed of 0.5216 m/s, whereas the OpenFOAM input file specifies 0.521646 m/s. The latter gives an exact volume flow rate of 8.444569 cm³/s. Increasing the number of radial intervals from 4 to 64 reduced the relative error of the trapezoidal rule from 6.25% to 0.024414%. The three-dimensional OpenFOAM and ANSYS simulations were outside the scope of this check.

## Reproducing the results

Run the following command from the assignment directory.

```sh
make reproduce
```

The project uses Python 3.10 or later, Make, Git and Tectonic. The verified versions were Python 3.14.3 and Tectonic 0.17.0. Calculations use only the Python standard library. Git fetches the pinned revision from GitHub. Tectonic downloads its TeX packages and fonts on the first build. The calculations require neither a flow solver nor external velocity fields.

| Command | Output |
|---|---|
| `make test` | Runs six tests covering velocity, pressure, flow rate and input validation. Writes `results/tests.txt`. |
| `make audit` | Verifies the SHA-256 checksum of the source notebook and evaluates its equations at two densities. Writes `results/audit.json`. |
| `make experiment` | Writes the reference quantities, the five grid estimates and 101 points for the plot to `results/reference.json`, `results/convergence.csv` and `results/profile.csv`. |
| `make reports` | Builds the plot, tables and both PDFs from saved results. Copies the Russian report to `report.pdf`. |

For an offline check of the notebook equations, run `python3 scripts/audit.py --source /path/to/pipe_verification` with a local repository containing revision `6195ce8`. Field names in the [configuration](configs/pipe.json) specify the units. The [checklist](CHECKLIST.md) maps the course requirements to the project files.
