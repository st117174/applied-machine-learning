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

    import json

    def load(name):
        return pd.read_csv(
            OUT / (name + ".csv"),
            keep_default_na=False,
            dtype={"raw": str, "key": str, "code": str},
        )

    a = load("answers")
    b = load("chemistry_answers")
    audit = []
    for group, model, title in [
        (a, "base", tr("Исходная I", "Base I")),
        (a, "adapted", tr("Адаптер I", "Adapter I")),
        (b, "base", tr("Исходная II", "Base II")),
        (b, "adapted", tr("Адаптер II", "Adapter II")),
    ]:
        d = group[group.model == model]
        wrong = d.raw.str.strip().str.len() != d.key.str.len()
        audit.append(
            [
                title,
                int((1 - d.valid).sum()),
                int((wrong & d.valid.eq(1)).sum()),
                int((~wrong & d.valid.eq(1) & d.full.eq(0)).sum()),
                int(d.full.sum()),
            ]
        )
    table("audit", audit)
    base = load("chemistry_baselines")
    matching = load("chemistry_matching")
    v = load("chemistry_validation")
    opt = json.loads((OUT / "chemistry_selection.json").read_text())
    m = matching[matching.by_row]
    val = pd.concat([base[(base["mode"] == opt["mode"]) & (base.kind != "match")], m])
    tab = []

    def line(title, df):
        return [title, int(df.score.sum()), int(df.full.sum())]

    for key, title in zip(
        ["old", "direct", "draft"],
        tr(
            ["Инструкция C", "Ограничение формата", "Предварительное решение"],
            ["Instruction C", "Format constraint", "Preliminary solution"],
        ),
    ):
        tab.append(line(title, base[base["mode"] == key]))
    tab.append(line(tr("По одной букве", "Row by row"), val))
    for k, frame in v.groupby("epoch"):
        tab.append(line(tr("Адаптер, эпоха ", "Adapter, epoch ") + str(k), frame))
    table("phase", tab)
    s = load("chemistry_scores")
    rows = []
    for r in s.sort_values(["scope", "year", "model"], ascending=[True, True, False]).itertuples():
        title = tr("Все", "All") if r.scope == "all" else tr("Первые", "First")
        name = tr("Исходная", "Base") if r.model == "base" else tr("Адаптер", "Adapter")
        rows.append([title, r.year, name, r.count, r.full, r.points, r.maximum])
    table("renew", rows)
    rows = []
    for kind, name in zip(
        ["pick", "many", "order", "xy", "table", "number"],
        tr(
            ["Два номера", "Все подходящие", "Порядок", "Пара X, Y", "Соответствие", "Число"],
            ["Two choices", "Select all", "Ordering", "Pair X, Y", "Matching", "Number"],
        ),
    ):
        t = b[b.kind == kind]
        z = t[t.model == "base"]
        d = t[t.model == "adapted"]
        rows.append(
            [
                name,
                len(z),
                z.full.sum(),
                d.full.sum(),
                z.score.sum(),
                d.score.sum(),
                z.maximum.sum(),
            ]
        )
    table("types", rows)
    new = load("chemistry_new")
    prompts = json.loads((ROOT / "data/examples.json").read_text())
    rows = []
    for code, d in new.groupby("code"):
        q = d.set_index("model")
        rows.append(
            [
                int(code) - 113,
                prompts[int(code)]["key"],
                q.loc["base", "raw"],
                q.loc["adapted", "raw"],
            ]
        )
    table("repeat", rows)
    h = read("chemistry_history")
    time = read("chemistry_timing")
    summary = {
        "ExtraTrain": fmt(h.training_seconds.iloc[-1], 3),
        "ExtraEncode": fmt(h.encoding_seconds.iloc[-1], 1),
        "ExtraPeak": fmt(opt["peak_mib"], 1),
        "ExtraTotal": fmt(opt["seconds"], 1),
        "ExtraTokens": int(h.tokens.iloc[-1]),
        "ExtraEpoch": opt["epoch"],
        "ExtraSize": (OUT / "chemistry.safetensors").stat().st_size,
        "ExtraExam": fmt(time.seconds.sum(), 1),
    }
    (GEN / f"fitextra_{lang}.tex").write_text(
        "\n".join(
            r"\newcommand{" + chr(92) + name + "}{" + str(value) + "}"
            for name, value in summary.items()
        )
        + "\n"
    )
