"""Generate both editions of LaTeX numbers and table rows from saved results."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
parameters = json.loads((ROOT / "configs/pipe.json").read_text())
reference = json.loads((RESULTS / "reference.json").read_text())
audit = json.loads((RESULTS / "audit.json").read_text())["density_check"]
with (RESULTS / "convergence.csv").open() as stream:
    convergence = list(csv.DictReader(stream))

for language in ("ru", "en"):
    def number(value, digits):
        text = f"{float(value):.{digits}f}"
        return text.replace(".", "{,}") if language == "ru" else text

    values = {
        "CaseRadius": (1000 * parameters["radius_m"], 2),
        "CaseMean": (parameters["mean_speed_m_s"], 6),
        "CaseNu": (1e5 * parameters["kinematic_viscosity_m2_s"], 2),
        "CaseRe": (reference["reynolds"], 2),
        "CaseAxis": (reference["max_speed_m_s"], 6),
        "CaseFlux": (1e6 * reference["discharge_m3_s"], 5),
        "CaseGradient": (reference["kinematic_drop_m_s2"], 3),
    }
    macros = {key: number(value, digits) for key, (value, digits) in values.items()}
    for key, data, columns in (
        ("AuditRows", audit, [("density_kg_m3", 0), ("notebook_re", 2),
                              ("notebook_axis_m_s", 4), ("expected_axis_m_s", 4)]),
        ("GridRows", convergence, [("intervals", 0), ("discharge_m3_s", 6),
                                   ("relative_error", 6), ("observed_order", 4)]),
    ):
        lines = []
        for row in data:
            cells = []
            for field, digits in columns:
                value = row[field]
                if value == "":
                    cells.append("---")
                    continue
                scale = {"discharge_m3_s": 1e6, "relative_error": 100}.get(field, 1)
                cells.append("$" + number(float(value) * scale, digits) + "$")
            lines.append(" & ".join(cells) + r" \\")
        macros[key] = "\n".join(lines)
    contents = "\n".join("\\newcommand{\\" + key + "}{" + value + "}" for key, value in macros.items())
    (ROOT / "reports" / f"values_{language}.tex").write_text(contents + "\n")
