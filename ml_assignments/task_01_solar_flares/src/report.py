"""Build shared numerical tables and black-and-white vector figures for both reports."""

import numpy as np
import pandas as pd

from data import OUT, ROOT

GEN = ROOT / "reports" / "generated"
SUBSETS = ["nested", "test", "transfer", "archive"]


def read(name, *keys):
    f = pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")
    return f.set_index(list(keys), verify_integrity=True) if keys else f


def plot(x, y, style):
    coordinates = " ".join(f"({a:.7g},{b:.7g})" for a, b in zip(x, y, strict=True))
    return r"\addplot[" + style + "] coordinates {" + coordinates + "};"


def render(lang):
    def tr(ru, en):
        return ru if lang == "ru" else en

    def fmt(x, d=3):
        value = f"{x:.{d}f}"
        if float(value) == 0:
            value = value.lstrip("-")
        return tr(value.replace(".", ","), value)

    def save(name, value):
        (GEN / f"{name}_{lang}.tex").write_text(value + "\n", encoding="utf-8")

    def interval(r):
        return "[" + fmt(r.low, 4) + tr(r"\,;\,", ", ") + fmt(r.high, 4) + "]"

    tables = []

    def rows(name, records):
        lines = [" & ".join(map(str, row)) + r" \\" for row in records]
        tables.append(r"\def\rows" + name + "{\n" + "\n".join(lines) + "\n}")

    names = dict(
        zip(
            ["train", "cv", *SUBSETS],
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
                    "Known classes",
                    "Class F",
                    "1969",
                ],
            ),
        )
    )
    names["full"] = tr("Все, 1978 г.", "All, 1978")
    labels = {
        "mean": tr("Среднее", "Mean"),
        "ols": tr("МНК, степень 1", "OLS, degree 1"),
        "physical": tr("МНК, три произведения", "OLS, three products"),
        "pairs": tr("МНК, степень 2", "OLS, degree 2"),
        "ridge": "Ridge",
        "lasso": "Lasso",
        "enet": "Elastic Net",
    }
    scales = {"raw": "$y$", "sqrt": r"$\sqrt{y}$", "log": r"$\ln(1+y)$"}
    rows(
        "classes",
        [
            [
                r.zurich,
                r.n,
                r.profiles,
                r.active,
                r.multiple,
                fmt(r.occurrence),
                fmt(r.excess),
                fmt(r.mean),
                fmt(r.variance),
            ]
            for r in read("class_spread").itertuples()
        ],
    )
    hypotheses = read("hypotheses", "hypothesis", "component")
    rows(
        "contrast",
        [
            [
                h,
                *[
                    fmt(hypotheses.loc[(h, k), "difference"])
                    for k in ("occurrence", "excess", "count")
                ],
                interval(hypotheses.loc[(h, "count")]),
            ]
            for h in ["H1", "H2"]
        ],
    )
    rows(
        "profiles",
        [
            [
                names[r.split],
                r.n,
                r.profiles,
                r.repeated,
                r.conflicting,
                fmt(r.min_rmse),
                fmt(r.max_r2),
            ]
            for r in read("profile_noise").query("component=='count'").itertuples()
        ],
    )
    controls = read("control_metrics", "model", "split")
    for title, subsets in [("fit", ["train", "cv"]), ("held", ["test", "transfer"])]:
        rows(
            title,
            [
                [
                    label,
                    *[
                        fmt(controls.loc[(model, k), metric])
                        for k in subsets
                        for metric in ("mae", "rmse", "r2")
                    ],
                ]
                for model, label in labels.items()
            ],
        )
    stats = read("scales", "scale")
    rows(
        "scales",
        [
            [
                label,
                fmt(stats.loc[k, "alpha"], 1),
                *[
                    fmt(controls.loc[(k, part), metric])
                    for part in ["cv", "test"]
                    for metric in ["mae", "rmse"]
                ],
                int(stats.loc[k, "test_negative"]),
                fmt(controls.loc[(k, "test"), "bias"]),
            ]
            for k, label in scales.items()
        ],
    )
    score = read("metrics", "split", "model")
    rows(
        "selected",
        [
            [
                names[k],
                int(score.loc[(k, "prediction"), "n"]),
                *[
                    fmt(score.loc[(k, "prediction"), c], 4)
                    for c in ["mae", "rmse", "r2", "mean_y", "mean_p"]
                ],
            ]
            for k in ["train", "cv", *SUBSETS]
        ],
    )
    comparison = read("comparison", "split", "model")
    rows(
        "methods",
        [
            [
                names[k],
                *[
                    fmt(comparison.loc[(k, model), "rmse"], 5)
                    for model in ["mean", "prior", "original", "weighted", "direct"]
                ],
            ]
            for k in SUBSETS
        ],
    )
    intervals = read("intervals", "split", "reference")
    direct = read("direct_intervals", "split", "reference")
    rows(
        "uncertainty",
        [
            [
                names[k],
                fmt(intervals.loc[(k, "prior"), "delta"], 5),
                interval(intervals.loc[(k, "prior")]),
                fmt(direct.loc[(k, "prior"), "delta"], 5),
                interval(direct.loc[(k, "prior")]),
            ]
            for k in SUBSETS
        ],
    )
    totals = read("totals", "split")
    rows(
        "totals",
        [
            [
                names[k],
                *[
                    int(totals.loc[k, c])
                    if c in ("active", "second", "y")
                    else fmt(totals.loc[k, c], 2)
                    for c in [
                        "active",
                        "occurrence",
                        "second",
                        "excess",
                        "y",
                        "prediction",
                        "prior",
                    ]
                ],
            ]
            for k in SUBSETS[1:]
        ],
    )
    parts = read("components", "split")
    rows(
        "parts",
        [
            [
                names[k],
                *[
                    fmt(parts.loc[k, c], 4)
                    for c in [
                        "baseline_brier",
                        "brier",
                        "extra_mse",
                        "cross",
                        "total",
                        "auc",
                    ]
                ],
            ]
            for k in SUBSETS
        ],
    )
    stability = read("stability")
    symbols = {
        "both": r"$I_2$",
        "wide": r"$I_3$",
        "both__mature": r"$I_2 M$",
        "wide__steady": r"$I_3 S$",
    }
    rows(
        "stable",
        [
            [
                symbols[t.feature],
                fmt(t.raw, 4),
                fmt(t.standard, 4),
                interval(t),
                fmt(t.positive * 100, 1),
                symbols[t.peer],
                fmt(t.r),
                fmt(t.without_peer, 4),
            ]
            for t in stability.itertuples()
        ],
    )
    bins = read("residual_bin")
    rows(
        "residual",
        [
            [
                t.bin,
                t.n,
                *[fmt(v) for v in (t.prediction, t.observed, t.residual, t.var_y, t.var_e)],
            ]
            for t in bins.itertuples()
        ],
    )
    transfer = read("novel", "split", "model")
    full = read("comparison", "split", "model")
    rows(
        "novel",
        [
            [
                names[split],
                int(full.at[(split, "original"), "n"]),
                fmt(full.at[(split, "mean"), "rmse"]),
                fmt(full.at[(split, "original"), "rmse"]),
                int(transfer.at[(split, "prediction"), "n"]),
                fmt(transfer.at[(split, "mean"), "rmse"]),
                fmt(transfer.at[(split, "prediction"), "rmse"]),
            ]
            for split in ("test", "transfer", "archive")
        ],
    )
    methods = {
        "mean": tr("Среднее обучения", "Training mean"),
        "zero": tr("Ноль", "Zero"),
        "sum_model": tr("Сумма двух прогнозов", "Two-component sum"),
        "positive": tr("Гребневая с ограничениями", "Nonnegative ridge"),
        "average_old": tr("Среднее двух моделей", "Average of both models"),
        "morphology": tr("Группы категорий", "Grouped features"),
        "partial_pooling": tr("Разные штрафы", "Differential penalties"),
        "poisson_identity": tr("Потери по Пуассону", "Poisson loss"),
        "selected_extension": tr("Выбор из трёх", "Selection among three"),
    }
    study = read("validation_metrics", "model")
    rows(
        "validation",
        [
            [label]
            + [
                fmt(study.at[key, col], 4)
                for col in ("rmse", "r2", "mae", "mae_zero", "mae_active")
            ]
            for key, label in methods.items()
        ],
    )
    limits = read("profile_noise", "split", "component").loc[("full", "count")]
    ref = study.loc["positive"]
    avg = study.loc["average_old"]
    poisson = study.loc["poisson_identity"]
    values = {
        "variableRows": int(limits.conflicting_rows),
        "singleProfiles": int(limits.profiles - limits.repeated),
        "rmseBound": fmt(limits.min_rmse, 5),
        "rBound": fmt(limits.max_r2, 5),
        "withinError": fmt(ref.within_mse, 5),
        "profileError": fmt(ref.profile_mse, 5),
        "overallError": fmt(ref.rmse**2, 5),
        "withinPercent": fmt(100 * ref.within_share, 2),
        "remainingError": fmt(0.60**2 - ref.within_mse, 5),
        "neededPercent": fmt(100 * (1 - (0.60**2 - ref.within_mse) / ref.profile_mse), 1),
        "rmseGain": fmt(100 * (1 - avg.rmse / ref.rmse), 2),
        "maeGain": fmt(100 * (1 - poisson.mae / ref.mae), 2),
        "seriesMean": fmt(ref.observed_multiple, 2),
        "seriesRidge": fmt(ref.forecast_multiple, 2),
        "seriesPoisson": fmt(poisson.forecast_multiple, 2),
        "seriesShare": fmt(100 * ref.multiple_share, 1),
        "rmseDelta": fmt(avg.delta_rmse, 5),
        "rmseLower": fmt(avg.rmse_low, 5),
        "rmseUpper": fmt(avg.rmse_high, 5),
    }
    tables.extend(
        r"\def" + "\\" + key + "{" + str(value).replace(",", "{,}") + "}"
        for key, value in values.items()
    )

    save("tables", "\n".join(tables))

    def panel(x, y, options, plots, width=".48", height="5.05"):
        settings = (
            "width="
            + width
            + r"\linewidth,height="
            + height
            + "cm,xlabel={"
            + x
            + "},ylabel={"
            + y
            + "},"
            + options
        )
        fmt_axis = r"\pgfkeys{/pgf/number format/use " + tr("comma", "period") + "}"
        return "\n".join(
            [
                r"\begin{tikzpicture}",
                r"\begin{axis}[" + settings + "]",
                fmt_axis,
                *plots,
                r"\end{axis}",
                r"\end{tikzpicture}",
            ]
        )

    grid = read("control_search").query("model=='ridge' and basis=='pairs'").sort_values("alpha")
    save(
        "curve",
        panel(
            tr(r"Штраф $\alpha$", r"Penalty $\alpha$"),
            tr("RMSE, вспышки", "RMSE (flares)"),
            "xmode=log,log basis x=10,ymajorgrids,grid style={gray!30},legend pos=north east",
            [
                plot(grid.alpha, grid.train_rmse, "black,dashed,mark=square*"),
                r"\addlegendentry{" + tr("Обучение", "Training") + "}",
                plot(grid.alpha, grid.rmse, "black,mark=o"),
                r"\addlegendentry{" + tr("Проверка", "Validation") + "}",
            ],
            ".84",
            "5.05",
        ),
    )

    var = read("scale_bins")
    lines = []
    for metric in ["variance_residual", "variance_count_residual"]:
        seq = []
        for (key, label), style in zip(
            scales.items(),
            [
                "solid,mark=o,mark size=3pt",
                "dashed,mark=triangle,mark size=2.2pt",
                "dotted,mark=square*,mark size=1pt",
            ],
            strict=True,
        ):
            group = var[var.scale == key]
            seq.extend(
                [
                    plot(group.bin, group[metric], "black,thick," + style),
                    r"\addlegendentry{" + label + "}",
                ]
            )
        lines.append(
            panel(
                tr("Группа прогноза", "Forecast group"),
                tr("Дисперсия", "Variance"),
                "xtick={1,2,3,4,5},ymin=0,ymax=2.24,ytick={0,0.5,1,1.5,2},legend pos=north west",
                seq,
            )
        )
    save("scales", r"\hfill".join(lines))

    outer = read("outer").query("repeat==0")
    panels = []
    for residual in [False, True]:
        y = outer.y - outer.prediction if residual else outer.y
        points = np.unique(np.round(np.column_stack([outer.prediction, y]), 6), axis=0)
        panels.append(
            panel(
                tr("Прогноз, вспышки", "Predicted count (flares)"),
                tr("Остаток, вспышки", "Residual (flares)")
                if residual
                else tr("Наблюдение, вспышки", "Observed count (flares)"),
                "xmin=-.05,xmax=1.86,xtick={0,0.5,1,1.5},ytick={-2,0,2,4,6,8}",
                [
                    plot([0, 1.85], [0, 0 if residual else 1.85], "dashed,black,no marks"),
                    plot(
                        points[:, 0],
                        points[:, 1],
                        "only marks,mark=*,mark size=1pt,black!75",
                    ),
                ],
            )
        )
    panels.append(
        panel(
            tr("Среднее, вспышки", "Mean (flares)"),
            tr("Дисперсия, вспышки$^2$", "Variance (flares$^2$)"),
            "xmin=0,xmax=.95,ymin=0,ymax=2.32,xtick={0,0.2,0.4,0.6,0.8}",
            [
                plot([0, 0.93], [0, 0.93], "black,dashed,no marks"),
                plot(bins.observed, bins.var_y, "only marks,mark=*,mark size=2pt"),
            ],
        )
    )
    classes = read("residual_zurich")
    panels.append(
        panel(
            tr("Цюрихский класс", "Zurich class"),
            tr("Средний остаток, вспышки", "Mean residual (flares)"),
            "xtick={1,2,3,4,5},xticklabels={"
            + ",".join(classes.zurich)
            + "},xmin=.5,xmax=5.5,ymin=-.07,ymax=.2,ytick={-0.05,0,0.05,0.1,0.15,0.2},yticklabel style={/pgf/number format/fixed}",
            [
                plot([0.5, 5.5], [0, 0], "black,dashed,no marks"),
                plot(range(1, 6), classes.residual, "only marks,mark=*,mark size=2pt"),
            ],
        )
    )
    save("diagnostics", r"\hfill".join(panels[:2]) + "\n\n" + r"\hfill".join(panels[2:]))

    # A horizontal interval is a paired resampling comparison at fixed predictions.
    compared = [k for k in methods if k not in ("mean", "zero", "positive")][::-1]
    marks = [plot([0, 0], [0.5, len(compared) + 0.5], "black,dashed,no marks")]
    for i, key in enumerate(compared, start=1):
        m = study.loc[key]
        marks.append(plot([1000 * m.rmse_low, 1000 * m.rmse_high], [i, i], "black,thick,no marks"))
        marks.append(plot([1000 * m.delta_rmse], [i], "only marks,mark=*,mark size=1.9pt"))
    save(
        "paired",
        panel(
            tr(
                r"Разность RMSE, тысячные доли вспышки",
                r"RMSE difference (thousandths of a flare)",
            ),
            "",
            "ytick={1,2,3,4,5,6},yticklabels={"
            + ",".join(methods[k] for k in compared)
            + "},xmin=-8,xmax=10,ymin=.5,ymax=6.5,xtick={-8,-6,-4,-2,0,2,4,6,8,10},"
            "xmajorgrids,grid style={gray!25},axis x line*=bottom,axis y line*=left",
            marks,
            width=".80",
            height="5.35",
        ),
    )

    def numeric(value, digits=5):
        return fmt(value, digits).replace(",", "{,}")

    history = read("history_metrics", "model")
    labels = {
        "full": tr("Все признаки", "All features"),
        "no_previous": tr("Без поля 6", "Omit field 6"),
        "no_dynamics": tr("Без полей 4–6", "Omit fields 4–6"),
    }
    lines = []
    for key, label in labels.items():
        row = history.loc[key]
        cells = [label, f"${numeric(row.rmse)}$", f"${numeric(row.mae, 4)}$"]
        if key == "full":
            cells.extend(["—", "—"])
        else:
            separator = tr(r"{;}\,", r"{,}\,")
            bounds = numeric(row.low) + separator + numeric(row.high)
            cells.extend([f"${numeric(row.delta_rmse)}$", f"$[{bounds}]$"])
        lines.append(" & ".join(cells) + r" \\")
    save("history", "\n".join(lines))


if __name__ == "__main__":
    GEN.mkdir(parents=True, exist_ok=True)
    for lang in ["ru", "en"]:
        render(lang)
