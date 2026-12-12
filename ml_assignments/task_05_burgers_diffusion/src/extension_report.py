"""Rebuild additional tables from the saved experiment."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
GEN = ROOT / "reports/generated"


def read(file):
    return pd.read_csv(OUT / (file + ".csv"), float_precision="round_trip")


for lang in ["ru", "en"]:

    def tr(ru, en):
        return ru if lang == "ru" else en

    def fmt(x, d=3):
        value = f"{x:.{d}f}"
        return value.replace(".", "{,}") if lang == "ru" else value

    def table(name, rows):
        body = "\n".join(" & ".join(str(v) for v in row) + r" \\" for row in rows)
        if (ROOT / "src/models.py").exists() and ROOT.name.startswith("task_01"):
            body = r"\newcommand{\rowsmore}{" + body + "}"
        (GEN / f"{name}_{lang}.tex").write_text(body + "\n")

    a = read("correction_errors")
    rows = []
    for pct in [5, 10]:
        for k, name in zip(
            ["physical", "ddpm", "cnn", "blind"],
            tr(
                ["Без сети", "DDPM", "CNN", "Без канала"], ["Physics", "DDPM", "CNN", "Channel off"]
            ),
        ):
            b = a[(a.density == pct) & (a.model == k)]
            v = b[b.draw >= 0].mean(numeric_only=True)
            rows.append(
                [
                    pct,
                    name,
                    *[fmt(1000 * v[s], 3) for s in ["rmse", "hidden", "sensor", "spread"]],
                    fmt(b[b.draw < 0].rmse.mean() * 1000, 3),
                    fmt(v.pde, 5),
                ]
            )
    table("more", rows)
