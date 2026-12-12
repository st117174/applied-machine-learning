"""Render tables and vector graphics from the saved numerical results only."""

import json

import pandas as pd

from data import OUT, ROOT

GEN = ROOT / "reports/generated"
GEN.mkdir(exist_ok=True)
m = pd.read_csv(OUT / "metrics.csv").set_index(["model", "split"])
grid = pd.read_csv(OUT / "search.csv")
hyp = pd.read_csv(OUT / "hypotheses.csv")
pred = pd.read_csv(OUT / "predictions.csv")
select = json.loads((OUT / "selection.json").read_text())


def coords(points):
    return " ".join(f"({float(x):.6g},{float(y):.6g})" for x, y in points)


def axis(options, plots):
    return (
        "\\begin{tikzpicture}\n\\begin{axis}["
        + options
        + "]\n"
        + "\n".join(plots)
        + "\n\\end{axis}\n\\end{tikzpicture}"
    )


def plot(style, points):
    return "\\addplot[" + style + "] coordinates {" + coords(points) + "};"


def render(lang):
    ru = lang == "ru"

    def tr(r, e):
        return r if ru else e

    def fmt(x, digits=3):
        value = f"{x:.{digits}f}"
        if value == "-0." + "0" * digits:
            value = value[1:]
        return value.replace(".", ",") if ru else value

    def write(name, content):
        (GEN / f"{name}_{lang}.tex").write_text(content + "\n")

    def rows(name, records):
        body = "\n".join(" & ".join(map(str, row)) + r" \\" for row in records)
        write(name, r"\def\rows" + name + "{" + body + "}")

    # Describe the fixed test predictions by outcome without fitting another model.
    counts = {}
    for model, prefix in [("scale_raw", "Raw"), ("scale_sqrt", "Root")]:
        test = pred[(pred.model == model) & (pred.split == "test")]
        for active, group in test.groupby(test.y > 0):
            suffix = "Active" if active else "Zero"
            counts[suffix + "Count"] = len(group)
            counts[prefix + suffix] = fmt((group.y - group.prediction).abs().mean())
    write(
        "outcomes",
        "\n".join(f"\\def\\{key}{{{value}}}" for key, value in counts.items()),
    )

    labels = {
        "mean": tr("Среднее", "Mean"),
        "ols_add": tr("МНК, степень 1", "OLS, degree 1"),
        "ols_physical": tr("МНК, физ. признаки", "OLS, physical terms"),
        "ols_pair": tr("МНК, степень 2", "OLS, degree 2"),
        "ridge": "Ridge",
        "lasso": "Lasso",
        "enet": "Elastic Net",
    }
    for mode, splits in [("fit", ["train", "cv"]), ("holdout", ["test", "transfer"])]:
        rows(
            mode,
            [
                [label]
                + [
                    fmt(m.loc[(key, s), v])
                    for s in splits
                    for v in ("mae", "rmse", "r2")
                ]
                for key, label in labels.items()
            ],
        )
    rows(
        "hyp",
        [
            [
                "H1" if h.hypothesis == "morphology" else "H2",
                h.n1,
                h.n0,
                fmt(h.mean1),
                fmt(h.mean0),
                fmt(h.difference),
                "[" + fmt(h.low) + "; " + fmt(h.high) + "]",
            ]
            for h in hyp.itertuples()
        ],
    )
    rows(
        "target",
        [
            [
                label,
                fmt(float(select["finalists"]["scale_" + key].split("/")[2]), 1),
                *[
                    fmt(m.loc[("scale_" + key, s), v])
                    for s in ("cv", "test")
                    for v in ("mae", "rmse")
                ],
                fmt(100 * m.loc[("scale_" + key, "test"), "negative"], 1),
                fmt(m.loc[("scale_" + key, "test"), "bias"]),
            ]
            for key, label in [
                ("raw", "$y$"),
                ("sqrt", r"$\sqrt y$"),
                ("log", r"$\log(1+y)$"),
            ]
        ],
    )
    spread = pd.read_csv(OUT / "profile_scales.csv")
    comparison = []
    for key, label in [("raw", "$y$"), ("sqrt", r"$\sqrt y$"), ("log", r"$\log(1+y)$")]:
        part = spread[spread.scale == key]
        var = part.variance_residual
        comparison.append(
            [
                label,
                part.negative_z.sum(),
                *[fmt(v) for v in var],
                fmt(var.max() / var.min(), 2),
            ]
        )
    rows("spread", comparison)
    text = [
        r"\pgfkeys{/pgf/number format/use comma}"
        if ru
        else r"\pgfkeys{/pgf/number format/use period}"
    ]
    for basis, style, title in [
        ("add", "black,mark=o", tr("Степень 1", "Degree 1")),
        ("pair", "black,dashed,mark=triangle", tr("Степень 2", "Degree 2")),
    ]:
        g = grid[
            (grid.family == "ridge") & (grid.target == "raw") & (grid.basis == basis)
        ].sort_values("alpha")
        text.extend(
            [plot(style, zip(g.alpha, g.rmse)), "\\addlegendentry{" + title + "}"]
        )
    penalty_label = tr(r"Сила штрафа $\alpha$", r"Penalty strength $\alpha$")
    error_label = tr("RMSE, вспышки", "RMSE (flares)")
    curve_axes = (
        r"width=.85\linewidth,height=5.1cm,xmode=log,log basis x=10,"
        + f"xlabel={{{penalty_label}}},ylabel={{{error_label}}},"
        + "legend pos=north east,ymajorgrids,grid style={gray!25}"
    )
    write("curve", axis(curve_axes, text))


if __name__ == "__main__":
    for language in ["ru", "en"]:
        render(language)
