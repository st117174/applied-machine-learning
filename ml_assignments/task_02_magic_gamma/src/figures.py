"""Generate bilingual vector figures from recorded predictions and CV results."""

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from plot_font import plot_font
from sklearn.metrics import precision_recall_curve, roc_curve

from common import CFG, OUT, ROOT

FIGURES = ROOT / "reports" / "figures"
STYLES = ["-", "--", "-.", ":", (0, (6, 2)), (0, (3, 1, 1, 1)), (0, (8, 2, 1, 2))]
SHADES = ["0.58", "0.37", "0.25", "0.50", "0.38", "0.12", "0.0"]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def render(lang):
    def tr(ru, en):
        return ru if lang == "ru" else en

    def num(value, digits=2):
        result = f"{value:.{digits}f}"
        return result.replace(".", ",") if lang == "ru" else result

    def save(fig, name):
        fig.savefig(
            FIGURES / f"{name}_{lang}.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)

    def panels(n=2, height=2.70):
        return plt.subplots(1, n, figsize=(6.45, height), layout="constrained")

    selection = json.loads((OUT / "selection.json").read_text())
    winner = selection["winner"]
    methods = list(CFG["grids"])
    m = read("metrics").set_index("method")
    v = read("thresholds").set_index("method")
    p, vs, search = read("predictions"), read("validation_scores"), read("search")
    pars = pd.json_normalize(search.params.map(json.loads))
    search = pd.concat([search, pars], axis=1)
    names = {
        **{k: k for k in methods},
        "Nine": tr("9 признаков", "9 features"),
        "Angle": tr("Угол", "Angle"),
    }
    hlabel, glabel = tr("Адроны", "Hadrons"), tr("Гамма", "Gamma")
    fprlabel = tr("Принятая доля фона", "Background acceptance")
    reclabel = tr("Полнота по гамма-событиям", "Gamma recall")
    errlabel = tr("Сбалансированная ошибка", "Balanced error")
    hist = read("angle_histogram")
    dist = read("splits").groupby("gamma").size()
    fig, (a, b) = panels(height=2.42)
    bars = a.bar([hlabel, glabel], dist, color=["0.67", "0.25"])
    a.set(ylabel=tr("Число событий", "Events"), ylim=(0, max(dist) * 1.24))
    a.bar_label(bars, labels=[f"{n}\n({num(100 * n / dist.sum(), 1)} %)" for n in dist], fontsize=8)
    for col, label, style in [("hadron", hlabel, "--"), ("gamma", glabel, "-")]:
        b.stairs(
            hist[col] / hist[col].sum(),
            [*hist.left_deg, hist.right_deg.iloc[-1]],
            color="black",
            ls=style,
            label=label,
        )
    b.set(
        xlabel=tr("Угол fAlpha, градусы", "fAlpha (degrees)"),
        ylabel=tr("Доля событий класса", "Fraction within class"),
        xlim=(0, 90),
    )
    b.legend()
    save(fig, "data")

    d = search[search.method.eq("Tree")].copy()
    d["depth"] = d.max_depth.fillna(100).astype(int)
    fig, axes = panels()
    for ax, metric, title in zip(
        axes,
        ["train_bal", "test_bal"],
        [tr("Обучение", "Training"), tr("Проверка", "Validation folds")],
    ):
        for j, (leaf, block) in enumerate(d.groupby("min_samples_leaf")):
            errors = 1 - block.groupby("depth")[metric].mean()
            ax.plot(
                range(len(errors)),
                errors,
                color="black",
                ls=STYLES[j],
                marker=["o", "v", "s"][j],
                ms=3,
                label=f"{int(leaf)}",
            )
        ax.set(
            title=title,
            xlabel=tr("Максимальная глубина", "Maximum depth"),
            ylim=(-0.01, 0.36),
            xticks=range(4),
            xticklabels=["3", "6", "12", r"$\infty$"],
        )
        ax.legend(
            title=tr("Мин. в листе", "Min. leaf size"),
            loc="lower left" if ax == axes[1] else "upper right",
            ncol=3,
            handlelength=1.5,
            columnspacing=0.7,
        )
    axes[0].set_ylabel(errlabel)
    save(fig, "depth")

    fig, (a, b) = panels(height=2.9)
    seeds, stages = read("seeds"), read("stages")
    g = seeds[seeds.model == "RF"].groupby("trees").balanced_error.agg(["mean", "std"])
    a.errorbar(
        range(len(g)), g["mean"], yerr=g["std"], fmt="o-", color="black", capsize=3, label="RF"
    )
    tree = seeds[seeds.model == "Tree"].balanced_error
    a.axhline(tree.mean(), ls="--", color=".35", label=tr("Дерево", "Tree"))
    a.fill_between([-0.2, 3.2], tree.mean() - tree.std(), tree.mean() + tree.std(), color=".84")
    a.set(
        xlabel=tr("Деревья в лесу", "Trees in forest"),
        ylabel=errlabel,
        xticks=range(len(g)),
        xticklabels=g.index,
    )
    a.legend()
    for j, (rate, block) in enumerate(stages.groupby("rate")):
        curve = block.groupby("iteration").balanced_error.mean()
        b.plot(curve.index, curve, ls=STYLES[j], color="black", label=num(rate))
    b.set(xlabel=tr("Итерации бустинга", "Boosting iterations"), ylabel=errlabel)
    b.legend(title=tr("Шаг обучения", "Learning rate"))
    save(fig, "ensembles")

    fig, axes = panels(height=2.70)
    for ax, method, x, y, fixed, fixedval in [
        (
            axes[0],
            "RF",
            "n_estimators",
            "min_samples_leaf",
            "max_features",
            selection["settings"]["RF"]["max_features"],
        ),
        (
            axes[1],
            "HGB",
            "max_iter",
            "learning_rate",
            "max_leaf_nodes",
            selection["settings"]["HGB"]["max_leaf_nodes"],
        ),
    ]:
        sub = search[(search.method == method) & (search[fixed] == fixedval)]
        mat = sub.pivot_table(values="test_recall5", index=y, columns=x, aggfunc="mean")
        ax.imshow(mat, cmap="Greys", vmin=0.45, vmax=0.72, aspect="auto")
        for i in range(len(mat)):
            for j in range(len(mat.columns)):
                value = mat.iloc[i, j]
                ax.text(
                    j,
                    i,
                    num(value, 3),
                    ha="center",
                    va="center",
                    color="white" if value > 0.60 else "black",
                )
        ax.set(
            xticks=range(len(mat.columns)),
            xticklabels=[int(k) for k in mat.columns],
            yticks=range(len(mat)),
            yticklabels=[num(k, 0 if method == "RF" else 2) for k in mat.index],
            title=method,
            xlabel=tr("Число деревьев", "Trees")
            if method == "RF"
            else tr("Итерации", "Iterations"),
            ylabel=tr("Мин. в листе", "Min. leaf size")
            if method == "RF"
            else tr("Шаг обучения", "Learning rate"),
        )
    save(fig, "grids")

    fig, ax = panels(1, 2.52)
    selected = (
        search[search.selected & search.method.isin(methods)]
        .groupby("method")
        .test_recall5.agg(["mean", "std"])
        .reindex(methods)
    )
    ax.bar(
        methods,
        selected["mean"],
        yerr=selected["std"],
        color=[".22" if k == winner else ".71" for k in methods],
        edgecolor=".15",
        linewidth=0.6,
        capsize=3,
    )
    ax.set(
        ylabel=tr(r"Полнота при фоне $\leq$ 5 %", r"Recall at $\leq$ 5% background"),
        ylim=(0, min(1, selected["mean"].max() + 0.13)),
    )
    save(fig, "ranking")

    fig, (a, b) = panels(height=3.10)
    for j, name in enumerate(methods):
        fpr, rec, _ = roc_curve(p.gamma, p[name])
        prec, r, _ = precision_recall_curve(p.gamma, p[name])
        a.plot(
            fpr,
            rec,
            color=SHADES[j],
            ls=STYLES[j],
            label=name + " " + num(m.loc[name, "roc_auc"], 3),
        )
        b.plot(
            r, prec, color=SHADES[j], ls=STYLES[j], label=name + " " + num(m.loc[name, "pr_auc"], 3)
        )
    a.set(xlabel=fprlabel, ylabel=reclabel, xlim=(0, 1), ylim=(0, 1.02))
    b.set(xlabel=reclabel, ylabel=tr("Чистота отбора", "Precision"), xlim=(0, 1), ylim=(0, 1.02))
    a.legend(
        loc="lower right",
        title="ROC-AUC",
        fontsize=7.1,
        labelspacing=0.24,
        frameon=True,
        edgecolor="none",
        framealpha=0.90,
    )
    b.legend(loc="lower left", title="PR-AUC", fontsize=7.1, labelspacing=0.24)
    save(fig, "curves")

    fig, (a, b) = panels(height=3.04)
    for j, name in enumerate(["Angle", "Nine", winner]):
        fpr, rec, _ = roc_curve(p.gamma, p[name], drop_intermediate=False)
        label = names[name] if name != winner else tr("10 признаков", "10 features")
        a.step(fpr, rec, where="post", color=[".45", ".22", "black"][j], ls=STYLES[j], label=label)
        a.plot(m.loc[name, "fpr"], m.loc[name, "recall"], ["s", "^", "o"][j], color="black", ms=4)
    a.axvline(0.05, ls=":", color=".55")
    a.set(xlim=(0, 0.10), ylim=(0, 1), xlabel=fprlabel, ylabel=reclabel)
    a.legend(loc="lower right")
    prec, rec, th = precision_recall_curve(vs.gamma, vs[winner])
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(rec), where=(prec + rec) > 0)
    for j, (curve, label) in enumerate(
        [(prec, tr("Чистота", "Precision")), (rec, tr("Полнота", "Recall")), (f1, "F1")]
    ):
        b.plot(th, curve[:-1], ls=STYLES[j], color="black", label=label)
    b.axvline(
        v.loc[winner, "threshold"],
        color=".45",
        ls=":",
        label=tr("Рабочий порог", "Operating point"),
    )
    b.set(
        xlabel=tr("Порог оценки гамма-класса", "Gamma score threshold"),
        ylabel=tr("Значение меры", "Metric value"),
        ylim=(0, 1.04),
    )
    b.legend(loc="lower left")
    save(fig, "operating")

    fig, (a, b) = panels(height=3.05)
    r = m.loc[winner]
    counts = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    matrix = counts / counts.sum(axis=1, keepdims=True)
    a.imshow(matrix, cmap="Greys", vmin=0, vmax=1)
    for i, j in np.ndindex(2, 2):
        a.text(
            j,
            i,
            num(100 * matrix[i, j], 1) + " %\n(" + str(int(counts[i, j])) + ")",
            ha="center",
            va="center",
            color="white" if matrix[i, j] > 0.55 else "black",
        )
    a.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=[hlabel, glabel],
        yticklabels=[hlabel, glabel],
        xlabel=tr("Решение", "Predicted class"),
        ylabel=tr("Истинный класс", "True class"),
        title="F1 = " + num(r.f1, 3),
    )
    importance = read("importance").drop(columns="repeat")
    mu = importance.mean().sort_values()
    b.barh(
        mu.index,
        mu,
        xerr=importance.std()[mu.index],
        color=".62",
        ec=".18",
        linewidth=0.45,
        capsize=2,
    )
    b.axvline(0, color="black", lw=0.6)
    b.set(
        xlabel=tr(r"Снижение полноты при фоне $\leq$ 5 %", r"Recall loss at $\leq$ 5% background")
    )
    save(fig, "interpretation")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        font = Path(tmp) / "NewCM10-Regular.otf"
        with font.open("wb") as stream:
            subprocess.run(
                ["tectonic", "-X", "bundle", "cat", font.name], stdout=stream, check=True
            )
        font = plot_font(font)
        font_manager.fontManager.addfont(font)
        mpl.rcParams.update(
            {
                "font.family": font_manager.FontProperties(fname=font).get_name(),
                "mathtext.fontset": "cm",
                "font.size": 9,
                "axes.labelsize": 9,
                "axes.titlesize": 10,
                "legend.fontsize": 7.7,
                "legend.title_fontsize": 8,
                "legend.frameon": False,
                "lines.linewidth": 1.3,
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )
        for lang in ("ru", "en"):
            render(lang)


if __name__ == "__main__":
    main()
