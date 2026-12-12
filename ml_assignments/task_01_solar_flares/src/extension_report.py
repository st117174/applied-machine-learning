"""Render the profile audit and the paired comparison of count forecasts."""

import numpy as np
import pandas as pd

from report import GEN, OUT, axis, plot


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def render(lang):
    ru = lang == "ru"

    def tr(first, second):
        return first if ru else second

    def fmt(number, digits=3):
        value = f"{number:.{digits}f}"
        if float(value) == 0:
            value = value.lstrip("-")
        return value.replace(".", ",") if ru else value

    def interval(low, high):
        return "[" + fmt(low, 4) + r"\,;\," + fmt(high, 4) + "]"

    def rows(name, records):
        body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in records)
        (GEN / f"{name}_{lang}.tex").write_text(
            r"\def\rows" + name + "{" + body + "}\n"
        )

    splits = dict(
        zip(
            ["train", "cv", "nested", "test", "transfer", "archive"],
            tr(
                [
                    "Обучение",
                    "Подбор",
                    "Внешние блоки",
                    "Известные классы",
                    "Класс F",
                    "1969 г.",
                ],
                [
                    "Training",
                    "Tuning",
                    "Outer folds",
                    "Familiar classes",
                    "Class F",
                    "1969",
                ],
            ),
        )
    )
    rows(
        "noise",
        [
            [
                splits[r.split],
                r.n,
                r.profiles,
                r.repeated,
                r.conflicting,
                fmt(r.rmse_floor),
                fmt(r.r2_ceiling),
            ]
            for r in read("profile_noise").itertuples()
        ],
    )
    grid = read("count_search").query("outer==-1")
    designs = dict(
        zip(
            ["levels", "structure", "links"],
            tr(
                ["Категории", "Строение", "Строение и взаимодействия"],
                ["Separate levels", "Morphology", "Morphology and interactions"],
            ),
        )
    )
    best = grid.loc[grid.groupby(["basis", "loss"]).rmse.idxmin()].set_index(
        ["basis", "loss"]
    )
    rows(
        "tuning",
        [
            [
                label,
                *[
                    fmt(best.loc[(key, loss), metric], 1 if metric == "penalty" else 4)
                    for loss in ["quadratic", "poisson"]
                    for metric in ("penalty", "rmse")
                ],
            ]
            for key, label in designs.items()
        ],
    )
    score = read("count_metrics").set_index(["split", "model"])
    records = []
    for split, label in splits.items():
        new = score.loc[(split, "count")]
        main = [
            label,
            int(new.n),
            fmt(new.mae, 4),
            fmt(new.rmse, 5),
            fmt(new.r2, 4),
            fmt(new.mean_p),
            fmt(new.mean_y),
        ]
        records.append(main)
    rows("forecast", records)
    records = []
    comparisons = read("count_intervals").set_index(["split", "reference"])
    for split in ["nested", "test", "transfer", "archive"]:
        for key, label in [
            ("mean", tr("Среднее", "Mean")),
            ("previous", "Elastic Net"),
        ]:
            ctrl = score.loc[(split, key)]
            effect = comparisons.loc[(split, key)]
            records.append(
                [
                    splits[split],
                    label,
                    fmt(ctrl.rmse, 5),
                    fmt(effect.delta, 5),
                    interval(effect.low, effect.high),
                ]
            )
    rows("more", records)
    support = read("count_support")
    rows(
        "support",
        [
            [
                splits[r.split],
                r.novel_rows,
                r.novel_vectors,
                fmt(r.rmse_mean),
                fmt(r.rmse_previous),
                fmt(r.rmse_count),
            ]
            for r in support.query("reference=='train' and basis=='model'").itertuples()
        ],
    )
    names = {
        "wide": "$W$",
        "both__asymmetric": "$BA$",
        "asymmetric__steady": "$AS$",
        "wide__steady": "$WS$",
        "asymmetric": "$A$",
        "both__steady": "$BS$",
    }
    rows(
        "stability",
        [
            [
                names[r.feature],
                fmt(r.standard),
                fmt(r.beta),
                interval(r.low, r.high),
                fmt(100 * r.positive, 2),
                names[r.peer],
                fmt(r.correlation),
                fmt(r.without_peer),
            ]
            for r in read("count_stability").itertuples()
        ],
    )
    bins = read("count_bin")
    classes = read("count_class")
    rows(
        "residual",
        [
            [
                r.bin,
                r.n,
                fmt(r.mean_p),
                fmt(r.mean_y),
                fmt(r.mean_residual),
                fmt(r.variance),
                fmt(r.resid_var),
            ]
            for r in bins.itertuples()
        ],
    )
    sample = read("count_outer").query("repeat==0")
    prefix = r"\pgfkeys{/pgf/number format/use " + tr("comma", "period") + "}"

    def panel(x, y, opts, base, points, size):
        options = (
            r"width=.485\linewidth,height=5.12cm,"
            + "xlabel={"
            + x
            + "},ylabel={"
            + y
            + "},"
            + opts
        )
        return axis(
            options,
            [
                prefix,
                plot("black,dashed,no marks", base),
                plot("only marks,mark=*,mark size=" + size + "pt,black!75", points),
            ],
        )

    charts = []
    for residual in [False, True]:
        y = sample.y - sample["count"] if residual else sample.y
        points = np.unique(np.round(np.column_stack([sample["count"], y]), 6), axis=0)
        base = [(0, 0), (1.85, 0 if residual else 1.85)]
        charts.append(
            panel(
                tr("Прогноз, вспышки", "Predicted count (flares)"),
                tr("Остаток, вспышки", "Residual (flares)")
                if residual
                else tr("Число вспышек", "Observed count (flares)"),
                "xmin=-0.06,xmax=1.86,xtick={0,0.5,1,1.5},ytick={-2,0,2,4,6,8}",
                base,
                points,
                "0.95",
            )
        )
    charts.append(
        panel(
            tr("Среднее, вспышки", "Mean count (flares)"),
            tr("Дисперсия, вспышки$^2$", "Variance (flares$^2$)"),
            "xmin=0,xmax=.93,ymin=0,ymax=2.3,xtick={0,0.2,0.4,0.6,0.8}",
            [(0, 0), (0.9, 0.9)],
            zip(bins.mean_y, bins.variance),
            "2",
        )
    )
    charts.append(
        panel(
            tr("Класс группы пятен", "Zurich class"),
            tr("Средний остаток, вспышки", "Mean residual (flares)"),
            "xtick={1,2,3,4,5},xticklabels={"
            + ",".join(classes["class"])
            + "},xmin=.5,xmax=5.5,ymin=-.06,ymax=.27,ytick={0,0.1,0.2}",
            [(0.5, 0), (5.5, 0)],
            zip(range(1, 6), classes.mean_residual),
            "2",
        )
    )
    (GEN / f"diagnostic_{lang}.tex").write_text(
        r"\hfill".join(charts[:2]) + "\n\n" + r"\hfill".join(charts[2:]) + "\n"
    )


if __name__ == "__main__":
    for language in ["ru", "en"]:
        render(language)
