"""Language-specific typesetting of the same evidence, without model fitting."""

from pathlib import Path
import json
import re
import pandas as pd
import numpy as np

R = Path("results")


def read(name):
    return pd.read_csv(R / (name + ".csv"))


fits = read("fits")
hist = pd.read_csv(R / "history.csv.gz")
rank = read("ranking").set_index("config")
split = read("split")
met = read("metrics").set_index(["part", "model"])
lock = json.loads((R / "freeze.json").read_text())["models"]
null = read("null")
main = ["LR", "LRX", "HGB", "Raw", "NoT", "MLP"]
labels = dict(LRX="LR+", Prior="Const")
cv = lambda k: "finalist" if k == "MLP" else "cv_" + k


def render(lang):
    path = Path("report/generated") / lang
    path.mkdir(parents=True, exist_ok=True)
    loc = lambda ru, en: ru if lang == "ru" else en

    def fmt(x, n=3):
        value = f"{x:.{n}f}"
        return value.replace(".", loc(",", ".")) if n else value

    def table(name, head, rows):
        body = [
            r"\begingroup\small\singlespacing\setlength{\tabcolsep}{3.2pt}\renewcommand{\arraystretch}{1.24}",
            r"\begin{tabular*}{\linewidth}{|@{\extracolsep{\fill}\hspace{4pt}}l"
            + "c" * (len(head) - 1)
            + r"|}\hline",
            " & ".join(head) + r"\\\hline",
        ]
        for row in rows:
            if row is None:
                body.append(r"\hline")
            else:
                assert len(row) == len(head)
                body.append(" & ".join(map(str, row)) + r"\\")
        body += [r"\hline\end{tabular*}\endgroup"]
        (path / (name + ".tex")).write_text("\n".join(body) + "\n")

    model = loc("Модель", "Model")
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
            loc("Строк", "Rows"),
            "$P$",
            r"$P$ (\%)",
            loc("Циклы", "Cycles"),
            loc("С меткой", "Marked"),
            loc("Серии", "Runs"),
            loc("Неполные", "Incomplete"),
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
            loc("Слои", "Layers"),
            loc("Ширина", "Width"),
            loc("Параметры", "Parameters"),
            loc("Эпоха", "Epoch"),
            "BCE",
            r"$\Delta$",
            "AP",
        ],
        rows,
    )
    a = read("controls").groupby(["config", "model"]).mean()
    rows = []
    for name, p in [
        (loc("Круг, MLP", "Disk, MLP"), a.loc["circle", "MLP"]),
        (loc("Константа", "Constant"), a.loc["circle", "Prior"]),
        (loc("Перестановка, MLP", "Shuffle, MLP"), a.loc["permuted", "MLP"]),
        (loc("50 перестановок, MLP", "50 shuffles, MLP"), null.mean()),
    ]:
        rows.append([name] + [fmt(p[k], 4) for k in ["bce", "ba", "auc", "ap"]])
    table("controls", [loc("Опыт", "Experiment"), "BCE", "BA", "ROC-AUC", "AP"], rows)
    rows = []
    for tag, name in [
        ("batch_16", loc("Исходные сигналы", "Original signals")),
        ("load", loc("Нормы нагрузки и скорости", "Load and speed norms")),
        ("gate", loc("Индикатор малого тока", "Low-current indicator")),
        ("speed", loc("Сжатые скорости", "Compressed speeds")),
        (
            "mechanics",
            loc("Нормы, индикатор, произведения", "Norms, indicator, products"),
        ),
        ("aug", loc("Полный набор", "All added features")),
        ("relative", loc("Относительные температуры", "Relative temperatures")),
        ("damped", loc("Ослабление температур", "Attenuated temperatures")),
        (
            "damped0.5",
            loc("То же, корень отношения частот", "Same, square-root weight"),
        ),
        ("damped1.0", loc("То же, отношение частот", "Same, full weight")),
        (
            "extra_features_phase",
            loc("Связь со сжатыми скоростями", "Compressed speed interactions"),
        ),
        (
            "extra_features_magnitude",
            loc("Добавление модулей", "Additional absolute values"),
        ),
    ]:
        r = rank.loc[tag]
        run = fits[fits.config == tag].iloc[0]
        rows.append(
            [
                name,
                run.dim,
                run.params,
                fmt(r.ap),
                fmt(r.minimum) + "–" + fmt(r.maximum),
            ]
        )
    table(
        "physics",
        [
            loc("Вход или изменение", "Inputs or change"),
            "$d$",
            loc("Параметры", "Parameters"),
            "AP",
            loc("Размах AP", "AP range"),
        ],
        rows,
    )
    rows = []
    for k in main:
        rec = lock[k]
        f = fits[fits.config == "refit_" + k]
        it = rec["epochs"]
        s = fits[fits.config == cv(k)]
        net = rec["config"]["model"] == "MLP"
        rows.append(
            [
                labels.get(k, k),
                rec["dim"],
                f.params.iloc[0] or "—",
                f"{s.epochs.min()}–{s.epochs.max()}" if net else "—",
                f"{min(it)}–{max(it)}" if min(it) != max(it) else str(it[0]),
                fmt(f.seconds.sum(), 3),
                *[
                    fmt(n)
                    for n in [
                        rank.loc[cv(k), "ap"],
                        met.loc[("I", k), "ap"],
                        met.loc[("T", k), "ap"],
                    ]
                ],
            ]
        )
    table(
        "summary",
        [
            model,
            "$d$",
            loc("Парам.", "Param."),
            loc("Стоп", "Stop"),
            loc("Шаги", "Steps"),
            loc("Время, с", "Time, s"),
            "AP D",
            "AP I",
            "AP T",
        ],
        rows,
    )
    rows = []
    for k in main:
        b = met.loc[("C", k)]
        scores = [
            rank.loc[cv(k) + suffix, "ap"] if cv(k) + suffix in rank.index else None
            for suffix in ["", "_313", "_617"]
        ]
        rows.append(
            [labels.get(k, k)]
            + [fmt(a) if a is not None else "—" for a in scores]
            + [fmt(b.ap), fmt(b.threshold, 5), int(b.tp), int(b.fp)]
        )
    table("cal", [model, "D", "313", "617", "AP C", r"$\tau$", "TP C", "FP C"], rows)
    rows = []
    err = []
    events = []
    for part in "IT":
        if part == "T":
            for group in (rows, err, events):
                group.append(None)
        for k in ["Prior"] + main:
            v = met.loc[(part, k)]
            key = [part, labels.get(k, k)]
            err.append(
                key
                + [int(v[c]) for c in ["tn", "fp", "fn", "tp"]]
                + [
                    fmt(v.precision) if v.tp + v.fp else "—",
                    fmt(v.recall),
                    fmt(v.fpr, 4),
                ]
            )
            rows.append(key + [fmt(v[c]) for c in ["ba", "f1", "auc", "ap", "at2"]])
            if k != "Prior":
                events.append(
                    key
                    + [
                        f"{int(v[a])}/{int(v[b])}"
                        for a, b in [
                            ("cycles_hit", "positive_groups"),
                            ("cycles_false", "negative_groups"),
                            ("runs_hit", "runs"),
                        ]
                    ]
                )
    table(
        "errors",
        [
            sample,
            model,
            "TN",
            "FP",
            "FN",
            "TP",
            loc("Точность", "Precision"),
            loc("Полнота", "Recall"),
            "FPR",
        ],
        err,
    )
    table(
        "scores",
        [sample, model, "BA", loc("Макро-F1", "Macro-F1"), "ROC-AUC", "AP", r"$R_{2}$"],
        rows,
    )
    table(
        "events",
        [
            sample,
            model,
            loc("Найдено циклов", "Cycles hit"),
            loc("Ложные циклы", "Cycles alerted in error"),
            loc("Найдено серий", "Runs hit"),
        ],
        events,
    )
    rows = []
    thr = read("thresholds")
    for s in (
        thr.query("part=='I' and model=='MLP'")
        .sort_values("threshold", ascending=False)
        .itertuples()
    ):
        t = thr[
            (thr.part == "T") & (thr.model == "MLP") & (thr.budget == s.budget)
        ].iloc[0]
        rows.append(
            [
                "—" if s.budget == "half" else fmt(100 * float(s.budget), 1),
                fmt(s.threshold, 4),
            ]
            + [
                u
                for j in [s, t]
                for u in [int(j.tp), int(j.fp), fmt(j.recall), fmt(j.fpr, 4)]
            ]
        )
    table(
        "cuts",
        [
            loc(r"Лимит, \%", r"Cap, \%"),
            r"$\tau$",
            "TP I",
            "FP I",
            "R I",
            "FPR I",
            "TP T",
            "FP T",
            "R T",
            "FPR T",
        ],
        rows,
    )
    rows = []
    for part in "IT":
        ind = read("individual")
        for r in ind[(ind.part == part) & (ind.model == "MLP")].itertuples():
            rows.append(
                [
                    part,
                    r.seed,
                    fmt(r.threshold, 4),
                    int(r.tp),
                    int(r.fp),
                    fmt(r.recall),
                    fmt(r.ap),
                    fmt(r.auc),
                ]
            )
        if part == "I":
            rows.append(None)
    table(
        "seeds",
        [sample, loc("Состояние", "Seed"), r"$\tau$", "TP", "FP", "R", "AP", "ROC-AUC"],
        rows,
    )
    rows = []
    for n in read("paired").itertuples():
        if n.part == "C" or n.contrast.endswith("NoT"):
            continue
        row = [n.part, n.contrast.replace("LRX", "LR+").replace("-", " $-$ ")]
        for col in ["ap", "recall", "at2"]:
            row.append(
                "["
                + fmt(getattr(n, col + "_lo")).replace("-", r"$-$")
                + r"\,;\,"
                + fmt(getattr(n, col + "_hi")).replace("-", r"$-$")
                + "]"
            )
        rows.append(row)
        if n.part == "I" and n.contrast.endswith("LRX"):
            rows.append(None)
    table(
        "uncertainty",
        [
            sample,
            loc("Разность", "Contrast"),
            r"$\Delta$AP",
            r"$\Delta R$",
            r"$\Delta R_2$",
        ],
        rows,
    )
    rows = []
    masks = read("masking").set_index(["part", "masked"])
    for mode, name in [
        ("observed", loc("Без замены", "Unchanged")),
        ("temperature", loc("Температуры", "Temperatures")),
        ("currents", loc("Токи суставов", "Joint currents")),
        ("speed", loc("Скорости", "Speeds")),
        ("tool", loc("Ток захвата", "Gripper current")),
    ]:
        rows.append(
            [name]
            + [
                v
                for p in "IT"
                for item in [masks.loc[(p, mode)]]
                for v in [int(item.tp), int(item.fp), fmt(item.ap)]
            ]
        )
    table(
        "masking",
        [
            loc("Замена медианой", "Median substitution"),
            "TP I",
            "FP I",
            "AP I",
            "TP T",
            "FP T",
            "AP T",
        ],
        rows,
    )
    total = fits.seconds.sum() + null.seconds.sum()
    rt = json.loads((R / "runtime.json").read_text())
    data = dict(
        NumFits=len(fits) + len(null),
        FitTime=fmt(total, 1),
        WallTime=fmt(rt["seconds"], 1) if rt else "—",
        Device=rt["cpu"].replace("_", r"\_") if rt else "CPU",
        Nconfigs=len(rank[rank.seeds == 2]),
        Nnet=(fits.params.gt(0) & fits.config.isin(hist.config)).sum() + len(null),
    )
    for part in "IT":
        a = met.loc[(part, "MLP")]
        for col in ["tp", "fn", "fp", "tn"]:
            data[part + col.upper()] = int(a[col])
        for col in ["recall", "ap", "fpr", "precision"]:
            data[part + col.upper()] = fmt(a[col], 4 if col == "fpr" else 3)
    (path / "numbers.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in data.items())
    )


for language in ["ru", "en"]:
    render(language)
