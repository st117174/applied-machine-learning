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

    rows = []
    for name, title in zip(
        ["mean", "fixed", "PCA", "FA"],
        tr(
            ["Среднее", "PCA без штрафа", "PCA со штрафом", "FA"],
            ["Mean", "Unpenalised PCA", "Penalised PCA", "FA"],
        ),
    ):
        a = read("pair_metrics").query("method == @name").rmse
        rows.append([title, *[fmt(v, 4) for v in [a.mean(), a.std(), a.min(), a.max()]]])
    table("more", rows)
