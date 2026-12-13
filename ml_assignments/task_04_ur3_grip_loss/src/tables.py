"""Language-specific typesetting of the same evidence, without model fitting."""

import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from operating_point import CANDIDATES, PRIMARY, REFERENCE, REVIEW

R = Path("results")


def read(name):
    return pd.read_csv(R / (name + ".csv"))


fits = read("fits")
hist = pd.read_csv(R / "history.csv.gz")
rank = read("ranking").set_index("config")
split = read("split")
null = read("null")


def render(lang):
    path = Path("report/generated") / lang
    path.mkdir(parents=True, exist_ok=True)

    def loc(ru, en):
        return ru if lang == "ru" else en

    def fmt(x, n=3):
        value = f"{x:.{n}f}"
        return value.replace(".", loc(",", ".")) if n else value

    def table(name, head, rows):
        body = [
            r"\begingroup\small\singlespacing\setlength{\tabcolsep}{3.2pt}\renewcommand{\arraystretch}{1.24}",
            r"\begin{tabular*}{\linewidth}{|@{\extracolsep{\fill}\hspace{4pt}}l"
            + "c" * (len(head) - 1)
            + r"|}\hline",
            r"\hfil " + " & ".join(head) + r"\\\hline",
        ]
        for row in rows:
            if row is None:
                body.append(r"\hline")
            else:
                assert len(row) == len(head)
                body.append(" & ".join(map(str, row)) + r"\\")
        body += [r"\hline\end{tabular*}\endgroup"]
        if name in {"models", "metrics", "levels", "update", "calibration", "temporal"}:
            body[0] = (
                body[0]
                .replace("3.2pt", "1.65pt")
                .replace("1.24", "1.06")
                .replace(r"\small", r"\fontsize{10.5}{12}\selectfont")
            )
        (path / (name + ".tex")).write_text("\n".join(body) + "\n")

    sample = loc("Блок", "Set")
    rows = []
    for part in ["2", "3", "4", "D", "C", "I", "T"]:
        x = split[split.part.isin(list("234") if part == "D" else [part])]
        rows.append(
            [
                part,
                len(x),
                x.y.sum(),
                fmt(100 * x.y.mean(), 2),
                x.cycle.nunique(),
                x[x.y == 1].cycle.nunique(),
                x[x.y == 1].series.nunique(),
                (x.missing > 0).sum(),
            ]
        )
        if part in ["4", "D"]:
            rows.append(None)
    table(
        "samples",
        [
            sample,
            loc("Число строк", "Rows"),
            "$P$",
            r"$P$ (\%)",
            loc("Число циклов", "Cycles"),
            loc("С меткой", "Marked"),
            loc("Число серий", "Runs"),
            loc("С пропуском", "Incomplete"),
        ],
        rows,
    )
    rows = []
    for tag in [
        "width_8",
        "width_16",
        "base",
        "width_64",
        "width_128",
        "width_256",
        "depth_1",
        "depth_3",
        "depth_4",
    ]:
        a = fits[fits.config == tag]
        h = hist[hist.config == tag].groupby(["fold", "seed"])
        config = json.loads((R / "configs.json").read_text())[tag]
        gap = h.val_loss.last() - h.train_loss.last()
        rows.append(
            [
                config["depth"],
                config["width"],
                a.params.iloc[0],
                fmt(a.chosen.median(), 1),
                fmt(h.val_loss.min().mean()),
                fmt(gap.mean()),
                fmt(rank.loc[tag, "ap"]),
            ]
        )
    table(
        "sizes",
        [
            loc("Глубина", "Layers"),
            loc("Ширина", "Width"),
            loc("Число параметров", "Parameter count"),
            loc("Эпоха", "Epoch"),
            "BCE",
            r"$\Delta$",
            "AP",
        ],
        rows,
    )
    directory = R / "ensemble"
    runs = pd.read_csv(directory / "fits.csv")
    dev = pd.read_csv(directory / "validation.csv")
    test = pd.read_csv(directory / "metrics.csv")
    pairs = pd.read_csv(directory / "paired.csv")
    locked = json.loads((directory / "freeze.json").read_text())
    rt = json.loads((R / "runtime.json").read_text())
    met = test.set_index(["stage", "part", "model", "budget"]).sort_index()

    def result(p, name="Mix", b=PRIMARY, stage="early"):
        return met.loc[stage, p, name, b]

    order = ["LR", "HGB", "Raw", "A", "B0", "B", "Mix"]

    def band(col):
        lo, hi = int(col.min()), int(col.max())
        return str(lo) if lo == hi else f"{lo}–{hi}"

    def validation(stage, k):
        a = dev[dev.stage == stage]
        return (
            sum(average_precision_score(df.y, df[k]) for _, df in a.groupby("fold")) / 3
        )

    rows = []
    for k in order:
        records = runs[
            (runs.stage == "early")
            & (runs.model.isin(["A", "B"]) if k == "Mix" else runs.model.eq(k))
        ]
        final = records[records.fold == 0]
        if k == "Mix":
            info = ["A+B", "—", "—", "—"]
        else:
            c = locked["configs"][k]
            dense = c["model"] == "MLP"
            layout = (
                rf"${c['depth']}\times{c['width']}$"
                if dense
                else ("100/5" if k == "HGB" else "19")
            )
            n = int(final.params.iloc[0]) if k != "HGB" else "—"
            info = [
                layout,
                n,
                c.get("batch", "—"),
                rf"$10^{{{int(round(math.log10(c['l2'])))}}}$" if dense else "—",
            ]
        stop = (
            band(records[records.fold > 0].epochs)
            if k not in ("Mix", "HGB", "LR")
            else "—"
        )
        steps = band(final.epochs) if k != "Mix" else "—"
        rows.append(
            [
                k,
                *info,
                stop,
                steps,
                fmt(final.seconds.sum(), 2),
                fmt(validation("early", k)),
                fmt(result("I", k).ap),
                fmt(result("T", k).ap),
            ]
        )
    table(
        "models",
        [
            loc("Метод", "Model"),
            loc("Схема", "Shape"),
            r"$K$",
            loc("Пакет", "Batch"),
            r"$\lambda$",
            loc("Стоп", "Stop"),
            loc("Число шагов", "Steps"),
            loc("Время, с", "Time, s"),
            "D",
            "I",
            "T",
        ],
        rows,
    )
    rows = []
    for p in "IT":
        if rows:
            rows.append(None)
        for k in order:
            z = result(p, k)
            rows.append(
                [
                    p,
                    k,
                    *[int(z[t]) for t in ("tn", "fp", "fn", "tp")],
                    fmt(z.precision) if z.tp + z.fp else "—",
                    *[fmt(z[t]) for t in ("recall", "ba", "f1", "auc", "ap", "at2")],
                ]
            )
    table(
        "metrics",
        [
            sample,
            loc("Метод", "Model"),
            "TN",
            "FP",
            "FN",
            "TP",
            "$Q$",
            "$R$",
            "BA",
            "F1",
            "ROC",
            "AP",
            r"$R_2$",
        ],
        rows,
    )
    rows = []
    for b in ("0.005", "0.01", "0.02", "0.05", "0.1"):
        a = result("I", b=b)
        z = result("T", b=b)
        rows.append(
            [
                fmt(100 * float(b), 1),
                fmt(a.threshold, 4),
                int(a.tp),
                int(a.fp),
                fmt(a.fpr * 100, 2),
                int(z.tp),
                int(z.fp),
                fmt(z.fpr * 100, 2),
                int(z.cycles_hit),
                int(z.cycles_false),
                int(z.runs_hit),
            ]
        )
    table(
        "levels",
        [
            loc("Лимит", "Limit"),
            r"$\tau$",
            "TP I",
            "FP I",
            "FPR I",
            "TP T",
            "FP T",
            "FPR T",
            loc("Охват", "Hits"),
            loc("Ложн.", "False"),
            loc("Число серий", "Runs"),
        ],
        rows,
    )
    rows = []
    for stage, name, title in [
        ("early", "Mix", loc("До обновления", "Original")),
        ("recalibrated", "Mix", loc("Только порог", "Threshold only")),
    ] + [("updated", k, k) for k in order]:
        if name == "LR":
            rows.append(None)
        z = result("L", name, stage=stage)
        ref = result("L", name, REFERENCE, stage)
        wide = result("L", name, REVIEW, stage)
        rows.append(
            [
                title,
                fmt(z.ap),
                int(z.tp),
                int(z.fp),
                int(z.fn),
                int(ref.tp),
                int(ref.fp),
                int(wide.tp),
                int(wide.fp),
                int(z.cycles_hit),
                int(z.cycles_false),
            ]
        )
    table(
        "update",
        [
            loc("Метод", "Model"),
            "AP",
            loc("TP 0,5", "TP 0.5"),
            loc("FP 0,5", "FP 0.5"),
            loc("FN 0,5", "FN 0.5"),
            "TP 2",
            "FP 2",
            "TP 5",
            "FP 5",
            loc("Охват", "Hits"),
            loc("Ложн.", "False"),
        ],
        rows,
    )
    cal = (
        pd.read_csv(directory / "calibration.csv")
        .set_index(["stage", "method", "budget"])
        .sort_index()
    )
    calrows = []
    for stage, title in [("early", "C"), ("updated", r"$\mathrm{C}^{+}$")]:
        if calrows:
            calrows.append(None)
        for budget in CANDIDATES:
            v = cal.loc[stage, "calibration", budget]
            h = cal.loc[stage, "held_cycle", budget]
            calrows.append(
                [
                    title,
                    fmt(100 * float(budget), 1),
                    fmt(v.threshold, 4),
                    int(v.tp),
                    int(v.fp),
                    f"{int(v.cycles_hit)}/{int(v.positive_cycles)}",
                    f"{int(v.runs_hit)}/{int(v.runs)}",
                    int(h.tp),
                    int(h.fp),
                ]
            )
    table(
        "calibration",
        [
            sample,
            loc("Лимит, %", "Limit, %").replace("%", r"\%"),
            r"$\tau$",
            "TP",
            "FP",
            loc("Число циклов", "Cycles"),
            loc("Число серий", "Runs"),
            r"TP$^*$",
            r"FP$^*$",
        ],
        calrows,
    )
    data = dict(
        NumFits=len(fits) + len(null) + len(runs),
        WallTime=fmt(rt["seconds"], 1),
        Device=rt["cpu"].replace("_", r"\_"),
        NumInterval=locked["gap_count"],
        NumTool=locked["tool_count"],
    )
    for label, budget in [("Strict", PRIMARY), ("Prior", REFERENCE)]:
        for method, suffix in [("calibration", "Cal"), ("held_cycle", "Cv")]:
            z = cal.loc["updated", method, budget]
            for k in ["tp", "fp", "cycles_hit", "runs_hit"]:
                data[label + suffix + k.replace("_", "").upper()] = int(z[k])
    for p, stage, b in [
        ("I", "early", PRIMARY),
        ("T", "early", PRIMARY),
        ("L", "updated", PRIMARY),
        ("W", "updated", REVIEW),
        ("S", "updated", REFERENCE),
        ("E", "early", PRIMARY),
    ]:
        z = result("L" if p in "WSE" else p, b=b, stage=stage)
        for name in ["tp", "fp", "fn", "cycles_hit", "cycles_false", "runs_hit"]:
            data[p + name.replace("_", "").upper()] = int(z[name])
        for name in ["recall", "precision", "ap", "fpr", "threshold"]:
            data[p + name.upper()] = fmt(z[name], 4 if name == "threshold" else 3)
    data["ToolTrials"] = len(locked["seeds"])
    for k, v in [("Light", "damped"), ("Half", "damped0.5"), ("Full", "damped1.0")]:
        data["Ap" + k] = fmt(rank.loc[v, "ap"])
    for key, stage, part, refstage, ref in [
        ("Gain", "updated", "L", "early", "Mix"),
        ("Tree", "early", "T", "early", "HGB"),
        ("Linear", "early", "T", "early", "LR"),
        ("Joint", "updated", "L", "updated", "B"),
        ("Gate", "updated", "L", "updated", "A"),
    ]:
        pair = pairs[
            (pairs.stage == stage)
            & (pairs.part == part)
            & (pairs.reference_stage == refstage)
            & (pairs.reference == ref)
        ].iloc[0]
        for end in ["lo", "hi"]:
            data[key + end.upper()] = fmt(pair["ap_" + end]).replace("-", "$-$")
        data[key + "Diff"] = fmt(
            result(part, stage=stage).ap - result(part, ref, stage=refstage).ap
        )
    for stage, prefix in [("early", "Base"), ("updated", "Fresh")]:
        for k in ["Mix", "A", "B"]:
            data[prefix + k] = fmt(validation(stage, k))
    temporal = read("temporal/metrics").set_index(["lag", "part"])
    columns = [loc("Сдвиг", "Lag")]
    for part in "ITL":
        columns.extend([f"AP ({part})", f"TP/FP ({part})"])
    rows = []
    for lag, label in enumerate([loc("Нет", "None"), "1", loc("1 и 2", "1 and 2")]):
        row = [label]
        for part in "ITL":
            record = temporal.loc[lag, part]
            row.extend([fmt(record.ap), f"{int(record.tp)}/{int(record.fp)}"])
        rows.append(row)
    table("temporal", columns, rows)
    for lag, suffix in [(1, "One"), (2, "Two")]:
        record = temporal.loc[lag, "L"]
        for key in ["ap", "low", "high", "delta_ap"]:
            data["Lag" + suffix + key.title().replace("_", "")] = fmt(record[key]).replace("-", "$-$")
    (path / "numbers.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in data.items())
    )


for language in ["ru", "en"]:
    render(language)
