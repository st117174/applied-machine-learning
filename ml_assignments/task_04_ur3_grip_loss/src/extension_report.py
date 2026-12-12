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
    for method, label in [("net", "MLP"), ("tree", "HGB")]:
        for q, name in zip(
            ["valid", "test", "late"],
            tr(["Проверка", "Интерп.", "Перенос"], ["Validation", "Early", "Late"]),
        ):
            a = read("group_metrics").query("model == @method and part == @q").iloc[0]
            rows.append(
                [
                    label,
                    name,
                    int(a.tn),
                    int(a.fp),
                    int(a.fn),
                    int(a.tp),
                    *[fmt(a[k]) for k in ["balanced", "macro", "roc", "pr", "ap"]],
                ]
            )
    table("more", rows)
