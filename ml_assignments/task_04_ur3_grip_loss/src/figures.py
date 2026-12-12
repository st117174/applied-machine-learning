"""Vector figures for the Russian and English reports, in physical page units."""

import io
import logging
import zipfile
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

# The legacy TeX table in CMU is not used by the PDF backend. The only
# roman face in the package has weight 500 (medium), also used for 400.
for logger in (
    "fontTools.subset",
    "fontTools.ttLib.tables._h_e_a_d",
    "matplotlib.font_manager",
):
    logging.getLogger(logger).setLevel(logging.ERROR)

FONT = Path("report/fonts/cmunrm.ttf")
font_manager.fontManager.addfont(FONT)
mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(fname=FONT).get_name(),
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "mathtext.fontset": "cm",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.labelpad": 3,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "legend.columnspacing": 1.7,
        "legend.handletextpad": 0.5,
        "lines.color": "black",
        "lines.linewidth": 1.05,
        "path.simplify": False,
    }
)
ROOT = Path("results")
MODELS = {"LR": ("--", "s"), "MLP": ("-", "o"), "HGB": ((0, (4, 2, 1, 2)), "D")}


def panel(height, rows=1, cols=2, **options):
    fig, axes = plt.subplots(rows, cols, figsize=(165 / 25.4, height / 25.4), **options)
    for ax in np.ravel(axes):
        ax.grid(axis="y", color=".78", lw=0.45, ls=(0, (2, 2)))
    return fig, axes


def key(style, name, mark=None, **options):
    return Line2D(
        [],
        [],
        color="k",
        linestyle=style,
        label=name,
        marker=mark,
        markersize=5,
        **options,
    )


def legend(fig, handles, y=1):
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=len(handles),
        borderaxespad=0,
        borderpad=0.25,
    )


def model_legend(fig, line=True, marks=True):
    legend(
        fig,
        [
            key(
                style if line else "",
                model,
                mark if marks else None,
                markerfacecolor="k" if model == "MLP" else "w",
            )
            for model, (style, mark) in MODELS.items()
        ],
    )


def marker(ax, x, y, model, curve=False):
    # A dot inside an open diamond preserves coincident operating points.
    size = {"LR": 5, "MLP": 4.1, "HGB": 8}[model] if curve else 4.8
    ax.plot(
        x,
        y,
        color="k",
        marker=MODELS[model][1],
        ms=size,
        ls="",
        mfc="k" if model == "MLP" else "w",
        mew=0.9,
        zorder=6 if model == "MLP" else 5,
        clip_on=False,
    )


def traces():
    """Preserve the recorded time axis and missing observations in the raw traces."""
    with zipfile.ZipFile("data/ur3.zip") as archive:
        frame = pd.read_excel(io.BytesIO(archive.read("dataset_02052023.xlsx")))
    frame.columns = frame.columns.str.strip()
    frame["time"] = pd.to_datetime(
        frame.Timestamp.str.strip('"'), utc=True, format="mixed"
    )
    return frame[frame.cycle.isin([2, 15, 36])]


class Figures:
    def __init__(self, lang):
        self.ru = lang == "ru"
        self.path = Path("report/generated") / lang
        self.path.mkdir(exist_ok=True, parents=True)
        self.parts = {
            "I": self.label("Интерполяция", "Interpolation"),
            "T": self.label("Перенос", "Transfer"),
        }

    def label(self, russian, english):
        return russian if self.ru else english

    def save(self, fig, name):
        if self.ru:

            def decimal(x, _):
                return f"{x:g}".replace(".", ",").replace("-", "−")

            for ax in fig.axes:
                for axis in (ax.xaxis, ax.yaxis):
                    if isinstance(
                        axis.get_major_formatter(), mpl.ticker.ScalarFormatter
                    ):
                        axis.set_major_formatter(FuncFormatter(decimal))
        fig.savefig(
            self.path / f"{name}.pdf",
            metadata={"CreationDate": None, "Creator": None, "Producer": None},
        )
        plt.close(fig)

    def signals(self, data):
        fig, axes = panel(84, 2, 3, sharex="col", sharey="row")
        fig.subplots_adjust(
            left=0.112, right=0.985, bottom=0.185, top=0.844, hspace=0.16, wspace=0.16
        )
        for col, (cycle, frame) in enumerate(data.groupby("cycle")):
            seconds = (frame.time - frame.time.iloc[0]).dt.total_seconds()
            runs = seconds.diff().gt(2).cumsum()
            pos = frame.grip_lost.astype(bool)
            axes[0, col].set_title(self.label("Цикл ", "Cycle ") + str(cycle), pad=4)
            for row, variable in enumerate(["Tool_current", "Current_J1"]):
                ax = axes[row, col]
                for _, points in frame.groupby(runs):
                    ax.plot(seconds.loc[points.index], points[variable], "k-", lw=0.9)
                ax.plot(seconds[pos], frame.loc[pos, variable], "ko", ms=3.1)
                ax.set_xlim(-0.7, seconds.max() + 0.6)
                ax.xaxis.set_major_locator(
                    MaxNLocator(5, integer=True, steps=[1, 2, 5, 10])
                )
        axes[0, 0].set(
            ylim=(0.02, 0.54),
            yticks=[0.1, 0.3, 0.5],
            ylabel=self.label("Ток захвата, А", "Gripper, A"),
        )
        axes[1, 0].set(
            ylim=(-4.4, -0.95),
            yticks=[-4, -3, -2, -1],
            ylabel=self.label("Ток J1, А", "Joint J1, A"),
        )
        fig.supxlabel(
            self.label("Время от начала цикла, с", "Time since cycle start, s"),
            y=0.01,
            fontsize=11,
        )
        legend(
            fig,
            [
                key(
                    "-", self.label("Утренний блок, прогрев", "Morning block, warm-up")
                ),
                key("", self.label("Потеря захвата", "Grip loss"), "o"),
            ],
        )
        self.save(fig, "signals")

    def learning(self, history):
        rows = history[(history.config == "finalist") & (history.fold == 2)]
        curves = list(rows.groupby("seed", sort=True))
        assert len(curves) == 5
        fig, axes = panel(73, sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.107, right=0.985, bottom=0.197, top=0.822, wspace=0.12
        )
        styles = ["-", "--", "-.", ":", (0, (6, 2, 1, 2, 1, 2))]
        names = [
            self.label("Обучение", "Training"),
            self.label("Проверка", "Validation"),
        ]
        for ax, title, loss in zip(axes, names, ["train_loss", "val_loss"]):
            ax.set_title(title, pad=4)
            matrix = rows.pivot(index="epoch", columns="seed", values=loss)
            ax.fill_between(
                matrix.index,
                matrix.min(axis=1),
                matrix.max(axis=1),
                color=".89",
                edgecolor="none",
            )
            for (_, block), style in zip(curves, styles):
                curve = block.sort_values("epoch")
                best = curve.loc[curve.best.eq(1)]
                assert len(best) == 1
                ax.plot(curve.epoch, curve[loss], color="k", ls=style, lw=0.9)
                ax.plot(best.epoch, best[loss], "k*", ms=7.5, zorder=5)
                ax.plot(
                    curve.epoch.iloc[-1],
                    curve[loss].iloc[-1],
                    "ko",
                    mfc="white",
                    mew=0.9,
                    ms=4,
                    zorder=6,
                )
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True, prune="lower"))
            ax.margins(x=0.04, y=0.1)
        axes[0].set_ylabel(self.label("Ошибка BCE", "BCE loss"))
        fig.supxlabel(self.label("Эпоха", "Epoch"), y=0.005, fontsize=11)
        lines = [key(style, str(seed)) for (seed, _), style in zip(curves, styles)]
        lines.extend(
            [
                key("", self.label("Выбор", "Best"), "*"),
                key("", self.label("Остановка", "Stop"), "o", mfc="w"),
                mpl.patches.Patch(fc=".89", label=self.label("Размах", "Range")),
            ]
        )
        fig.legend(
            handles=lines,
            loc="upper center",
            ncol=len(lines),
            borderaxespad=0,
            handlelength=1.6,
            handletextpad=0.3,
            columnspacing=0.9,
            borderpad=0.25,
        )
        self.save(fig, "learning")

    def norms(self, history):
        fig, axes = panel(106, 2, 2, sharex="col")
        fig.subplots_adjust(
            left=0.119, right=0.983, bottom=0.144, top=0.87, wspace=0.33, hspace=0.16
        )
        styles = ["-", "--", "-.", ":", (0, (6, 2, 1, 2, 1, 2))]
        max_layers = 0
        for col, config in enumerate(["finalist", "lr_high"]):
            block = history[
                (history.config == config) & (history.fold == 2) & (history.seed == 11)
            ].sort_values("epoch")
            assert not block.empty
            axes[0, col].set_title(
                (
                    self.label("Итоговая MLP", "Selected MLP")
                    if col == 0
                    else self.label("Шаг 0,3", "Learning rate 0.3")
                ),
                pad=5,
            )
            for row, name in enumerate(["grad", "weight"]):
                ax = axes[row, col]
                for layer, style in enumerate(styles, 1):
                    column = name + str(layer)
                    if column in block and block[column].notna().any():
                        ax.plot(block.epoch, block[column], color="k", ls=style)
                        max_layers = max(layer, max_layers)
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
                ax.margins(x=0.02, y=0.12)
        axes[0, 0].set_ylabel(self.label("Норма градиента", "Gradient norm"))
        axes[1, 0].set_ylabel(self.label("Норма весов", "Weight norm"))
        fig.supxlabel(self.label("Эпоха", "Epoch"), y=0.005, fontsize=11)
        legend(
            fig,
            [
                key(styles[i], self.label("Слой ", "Layer ") + str(i + 1))
                for i in range(max_layers)
            ],
        )
        self.save(fig, "norms")

    def paths(self, history):
        """One paired change in each panel. The same initialization and fold are used."""
        runs = history[(history.fold == 2) & (history.seed == 11)]
        cases = {
            "width_256": self.label("Ширина 256", "Width 256"),
            "depth_4": self.label("Четыре скрытых слоя", "Four hidden layers"),
            "activation_tanh": self.label("Активация tanh", "Activation tanh"),
            "optimizer_SGD": self.label("Оптимизатор SGD", "Optimizer SGD"),
            "batch_16": self.label("Мини-пакет 16", "Batch size 16"),
            "l2_0.01": self.label("Коэффициент L2 0,01", "L2 coefficient 0.01"),
            "lr_3e-05": self.label("Шаг 0,00003", "Learning rate 0.00003"),
            "lr_high": self.label("Шаг 0,3", "Learning rate 0.3"),
        }
        fig, axes = panel(166, 4, 2)
        fig.subplots_adjust(
            left=0.128, right=0.979, top=0.92, bottom=0.08, hspace=0.60, wspace=0.26
        )
        for ax, (tag, title) in zip(axes.ravel(), cases.items()):
            for name, style in [("base", "--"), (tag, "-")]:
                block = runs[runs.config == name].sort_values("epoch")
                best = block[block.best.eq(1)]
                assert len(best) == 1
                ax.plot(block.epoch, block.val_loss, color="k", ls=style, lw=1.1)
                ax.plot(best.epoch, best.val_loss, "ko", ms=3.8, zorder=4)
            ax.set_title(title, pad=4)
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=True, prune="lower"))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=0.025, y=0.1)
            if tag == "lr_high":
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
                ax.set_yticks(
                    [0.2, 1, 5, 10], [self.label("0,2", "0.2"), "1", "5", "10"]
                )
        fig.supylabel(
            self.label("Проверочная ошибка BCE", "Validation BCE loss"),
            x=0.002,
            fontsize=11,
        )
        fig.supxlabel(self.label("Эпоха", "Epoch"), y=0.005, fontsize=11)
        legend(
            fig,
            [
                key("--", self.label("Базовая MLP", "Reference MLP")),
                key("-", self.label("Изменённая MLP", "Modified MLP")),
                key("", self.label("Лучшая эпоха", "Best epoch"), "o"),
            ],
        )
        self.save(fig, "paths")

    def sensitivity(self, screen):
        names = {
            "width": self.label("Ширина", "Hidden units per layer"),
            "depth": self.label("Число скрытых слоёв", "Hidden layers"),
            "params": self.label("Число параметров", "Trainable parameters"),
            "activation": self.label("Активация", "Activation"),
            "optimizer": self.label("Оптимизатор", "Optimizer"),
            "lr": self.label("Шаг обучения", "Learning rate"),
            "batch": self.label("Размер мини-пакета", "Mini-batch size"),
            "l2": self.label("Коэффициент L2", "L2 coefficient"),
        }
        fig, axes = panel(177, 4, 2, sharey=True)
        fig.subplots_adjust(
            left=0.118, right=0.981, top=0.974, bottom=0.077, hspace=0.79, wspace=0.16
        )
        for ax, (factor, name) in zip(axes.ravel(), names.items()):
            if factor == "params":
                block = screen[screen.factor.isin(["width", "depth"])].copy()
                block = block.drop_duplicates(["params", "fold", "seed"])
                block["level"] = block.params.astype(int)
            else:
                block = screen[screen.factor == factor].copy()
            categorical = factor in ["activation", "optimizer"]
            if not categorical:
                block["level"] = pd.to_numeric(block.level)
            block["error"] = 1 - block.ap
            values = block.groupby("level").error.agg(["mean", "min", "max"])
            x = np.arange(len(values))
            labels = list(values.index)
            if factor == "lr":
                labels = [
                    r"$3\cdot10^{%d}$" % int(np.rint(np.log10(v / 3))) for v in labels
                ]
            elif factor == "l2":
                labels = [
                    "0" if v == 0 else r"$10^{%d}$" % int(np.rint(np.log10(v)))
                    for v in labels
                ]
            elif factor == "params":
                labels = [str(n) for n in labels]
            else:
                labels = [str(v) if categorical else str(int(v)) for v in labels]
            avg = values["mean"]
            ax.errorbar(
                x,
                avg,
                [avg - values["min"], values["max"] - avg],
                fmt="ko",
                ls="" if categorical or factor == "params" else "-",
                ms=4.2,
                lw=0.9,
                capsize=3,
                elinewidth=0.78,
            )
            ax.set_xticks(x, labels, rotation=40 if factor == "params" else 0)
            ax.set_xlim(-0.48, len(x) - 0.52)
            ax.set_xlabel(name)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(y=0.10)
        fig.supylabel(self.label("Ошибка 1 − AP", "Error 1 − AP"), x=0.008, fontsize=11)
        self.save(fig, "sensitivity")

    def curves(self, predictions, metrics):
        for kind in ("pr", "roc", "alarms"):
            fig, axes = panel(74, sharey=kind != "alarms")
            fig.subplots_adjust(
                left=0.112,
                right=0.97,
                bottom=0.197,
                top=0.822,
                wspace=0.28 if kind == "alarms" else 0.13,
            )
            for ax, (part, title) in zip(axes, self.parts.items()):
                data = predictions[predictions.part == part]
                y = data.y.astype(bool).to_numpy()
                ax.set_title(title, pad=4)
                ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6))
                if kind != "alarms":
                    ax.set(
                        xlim=(-0.033, 1.01),
                        ylim=(-0.038, 1.032),
                        yticks=np.linspace(0, 1, 6),
                    )
                if kind == "pr":
                    ax.axhline(y.mean(), c=".4", ls=":", lw=0.9)
                elif kind == "roc":
                    ax.plot([0, 1], [0, 1], c=".4", ls=":", lw=0.9)
                else:
                    ax.set_yscale("log", base=10)
                    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
                    ticks = [1, 2, 6, 21, 101, 501, 2001]
                    ax.set_yticks(ticks, [str(x - 1) for x in ticks])
                    ax.set_ylim(0.7, 1.25 * (1 + (~y).sum()))
                for model, (style, _) in MODELS.items():
                    score = data[model].to_numpy()
                    q = metrics.loc[part, model].threshold
                    hit = score >= q
                    tp, fp = y[hit].sum(), (~y[hit]).sum()
                    recall = tp / y.sum()
                    if kind == "pr":
                        precision, r, _ = precision_recall_curve(y, score)
                        ax.step(r, precision, where="post", c="k", ls=style)
                        if tp + fp:
                            marker(ax, recall, tp / (tp + fp), model, curve=True)
                    elif kind == "roc":
                        fpr, tpr, _ = roc_curve(y, score)
                        ax.plot(fpr, tpr, color="k", ls=style)
                        marker(ax, fp / (~y).sum(), recall, model, curve=True)
                    else:
                        # Keep tied negative scores together. At equality the alarm fires.
                        negatives = np.sort(score[~y])
                        grid = np.unique(np.r_[0, negatives, 1])
                        false_alarms = len(negatives) - np.searchsorted(negatives, grid)
                        ax.step(grid, 1 + false_alarms, where="pre", c="k", ls=style)
                        marker(ax, q, 1 + fp, model)
            labels = {
                "pr": (
                    self.label("Полнота", "Recall"),
                    self.label("Точность", "Precision"),
                ),
                "roc": (
                    self.label("Доля ложных тревог", "False positive rate"),
                    self.label("Полнота", "Recall"),
                ),
                "alarms": (
                    self.label("Порог", "Threshold"),
                    self.label("Ложные тревоги, шт.", "False alarms, count"),
                ),
            }
            axes[0].set_ylabel(labels[kind][1])
            fig.supxlabel(labels[kind][0], y=0.003, fontsize=11)
            model_legend(fig)
            self.save(fig, kind)

    def transfer(self, metrics):
        fig, axes = panel(65, cols=3)
        fig.subplots_adjust(
            left=0.081, right=0.985, bottom=0.143, top=0.782, wspace=0.45
        )
        for ax, metric, name in zip(
            axes,
            ["ap", "recall", "fpr"],
            ["AP", self.label("Полнота", "Recall"), "FPR"],
        ):
            ax.set_title(name)
            ax.set_xticks([0, 1], list(self.parts.keys()))
            ax.set_xlim(-0.48, 1.48)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ceiling = 0
            for offset, model in zip([-0.255, 0, 0.255], MODELS):
                rows = metrics.loc[[(part, model) for part in self.parts]]
                x = np.arange(2) + offset
                lo = rows[metric + "_lo"].to_numpy()
                hi = rows[metric + "_hi"].to_numpy()
                ax.vlines(x, lo, hi, color="k", lw=0.85)
                for limits in (lo, hi):
                    ax.hlines(limits, x - 0.06, x + 0.06, color="k", lw=0.85)
                marker(ax, x, rows[metric].to_numpy(), model)
                ceiling = max(ceiling, np.max(hi), rows[metric].max())
            ax.set_ylim(-0.052 * ceiling, 1.07 * ceiling if ceiling else 1)
        model_legend(fig, line=False)
        self.save(fig, "transfer")

    def thermal(self, predictions, metrics):
        fig, axes = panel(88, sharex=False)
        fig.subplots_adjust(
            left=0.210, right=0.971, bottom=0.158, top=0.865, wspace=0.8
        )
        bins = [-np.inf, 30, 32, 34, 35, 37, np.inf]
        names = ["<30", "30–32", "32–34", "34–35", "35–37", "37+"]
        grouped = []
        for part in self.parts:
            data = predictions[predictions.part == part]
            cat = pd.cut(data.Temperature_T0, bins, right=False, labels=False)
            for i, block in data.groupby(cat, sort=True):
                grouped.append((part, names[int(i)], block))
        for truth, ax in zip([1, 0], axes):
            labels = []
            for row, (part, name, block) in enumerate(grouped):
                subset = block[block.y == truth]
                labels.append(f"{part}   {name}  ({len(subset)})")
                if subset.empty:
                    continue
                for offset, model in zip([-0.255, 0, 0.255], MODELS):
                    decision = subset[model] >= metrics.loc[part, model].threshold
                    rate = (decision != truth).mean()
                    marker(ax, rate, row + offset, model)
            ax.set_yticks(np.arange(len(labels)), labels)
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            if truth:
                ax.set_xticks(np.linspace(0, 1, 6))
                ax.set_xlim(-0.04, 1.04)
            else:
                high = max(0.02, ax.get_xlim()[1])
                ax.set_xlim(-0.04 * high, high)
            ax.set_xlabel(
                self.label("Доля пропусков", "Miss rate")
                if truth
                else self.label("Доля ложных тревог", "False positive rate")
            )
        fig.supylabel(
            self.label("Температура T0, °C", "T0 temperature, °C"), x=0.003, fontsize=11
        )
        model_legend(fig, line=False)
        self.save(fig, "thermal")


def main():
    raw = traces()
    history = pd.read_csv(ROOT / "history.csv.gz")
    screen = pd.read_csv(ROOT / "screen.csv")
    predictions = pd.read_csv(ROOT / "predictions.csv")
    metrics = pd.read_csv(ROOT / "metrics.csv")
    metrics = metrics.set_index(["part", "model"]).sort_index()
    for lang in ("ru", "en"):
        figures = Figures(lang)
        figures.signals(raw)
        figures.learning(history)
        figures.norms(history)
        figures.sensitivity(screen)
        figures.paths(history)
        figures.curves(predictions, metrics)
        figures.transfer(metrics)
        figures.thermal(predictions, metrics)


if __name__ == "__main__":
    main()
