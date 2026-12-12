"""Supply the two training sections with numbers from the same validation logs."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd

from figures import Figures, key, panel


def diagnostics(results):
    history = pd.read_csv(results / "history.csv.gz")
    ranks = pd.read_csv(results / "ranking.csv").set_index("config")
    control = pd.read_csv(results / "controls.csv")
    control_ba = control.groupby(["config", "model"]).ba.mean()
    shuffles = pd.read_csv(results / "null.csv")
    runs = history[(history.fold == 2) & (history.seed == 11)].sort_values("epoch")
    best = runs[runs.best == 1].set_index("config")
    a = runs[runs.config == "finalist"]
    large_step = runs[runs.config == "lr_high"]
    screen = history[history.config.isin(["base", "width_64", "depth_3"])]
    last = screen.groupby(["config", "fold", "seed"]).last()
    gaps = (last.val_loss - last.train_loss).groupby("config").mean()
    return {
        "Circle": (control_ba["circle", "MLP"], 4),
        "Prior": (control_ba["circle", "Prior"], 1),
        "Permuted": (control_ba["permuted", "MLP"], 4),
        "ShuffleMean": (shuffles.ba.mean(), 4),
        "ShuffleSD": (shuffles.ba.std(), 4),
        "WithLabels": (ranks.at["finalist", "ap"], 3),
        "WithoutLabels": (ranks.at["permuted_D", "ap"], 3),
        "GapBase": (gaps["base"], 3),
        "GapWide": (gaps["width_64"], 3),
        "GapDeep": (gaps["depth_3"], 3),
        "BaseAP": (ranks.at["base", "ap"], 3),
        "BatchAP": (ranks.at["batch_16", "ap"], 3),
        "WideBCE": (best.at["width_256", "val_loss"], 3),
        "WideEpoch": (best.at["width_256", "epoch"], 0),
        "BatchBCE": (best.at["batch_16", "val_loss"], 3),
        "BaseEpoch": (best.at["base", "epoch"], 0),
        "BaseBCE": (best.at["base", "val_loss"], 3),
        "TanhBCE": (best.at["activation_tanh", "val_loss"], 3),
        "SgdEpoch": (best.at["optimizer_SGD", "epoch"], 0),
        "SgdBCE": (best.at["optimizer_SGD", "val_loss"], 3),
        "PenaltyEpoch": (best.at["l2_0.01", "epoch"], 0),
        "PenaltyBCE": (best.at["l2_0.01", "val_loss"], 3),
        "SlowBCE": (best.at["lr_3e-05", "val_loss"], 3),
        "PeakBCE": (large_step.val_loss.max(), 2),
        "StartNorm": (a.weight1.iloc[0], 2),
        "EndNorm": (a.weight1.iloc[-1], 2),
        "FastNorm": (large_step.weight1.iloc[0], 2),
    }


def nested_runs(folder):
    """First outer fold of the morning experiment. Outer scores are never used."""
    logs = pd.read_csv(folder / "history.csv.gz")
    curves = logs.query('stage == "early" and fold == 1 and model in ["A", "B"]')
    selected = curves[curves.best == 1].groupby("model").epoch
    members = pd.read_csv(folder / "folds.csv").query('stage == "early" and fold == 1')
    labels = pd.read_csv(folder / "split.csv")[["Num", "y"]]
    groups = members.merge(labels, on="Num", validate="one_to_one").groupby("role")
    stats = {}
    for model in ("A", "B"):
        epochs = selected.get_group(model)
        assert len(epochs) == 5
        stats[model + "First"] = (epochs.min(), 0)
        stats[model + "Last"] = (epochs.max(), 0)
    for role in ("fit", "stop"):
        split = groups.get_group(role)
        stats[role.title() + "Rows"] = (len(split), 0)
        stats[role.title() + "Positive"] = (split.y.sum(), 0)
    return curves, stats


def learning(curves, lang):
    """Use one loss scale for both partitions and mark selected and last epochs."""
    output = Figures(lang)
    loc = output.label
    fig, axes = panel(92, 2, 2, sharey="row", sharex="row")
    fig.subplots_adjust(
        left=0.106, right=0.985, bottom=0.143, top=0.856, hspace=0.29, wspace=0.105
    )
    styles = ["-", "--", "-.", ":", (0, (6, 2, 1, 2, 1, 2))]
    seeds = sorted(curves.seed.unique())
    assert len(seeds) == len(styles)
    axes[0, 0].set_title(loc("Обучение", "Training"), pad=4)
    axes[0, 1].set_title(loc("Внутренняя проверка", "Inner validation"), pad=4)
    for row, model in enumerate(("A", "B")):
        data = curves[curves.model == model].sort_values("epoch")
        axes[row, 0].set_ylabel(model + " · BCE")
        for ax, metric in zip(axes[row], ("train_loss", "val_loss")):
            table = data.pivot(index="epoch", columns="seed", values=metric)
            ax.fill_between(
                table.index, table.min(axis=1), table.max(axis=1), color=".84", lw=0
            )
            for seed, style in zip(seeds, styles):
                trace = data[data.seed == seed]
                best = trace[trace.best == 1]
                assert len(best) == 1
                ax.plot(trace.epoch, trace[metric], color="black", ls=style, lw=0.9)
                ax.plot(best.epoch, best[metric], "k*", ms=6.7, zorder=5)
                ax.plot(
                    trace.epoch.iloc[-1],
                    trace[metric].iloc[-1],
                    "ko",
                    mfc="white",
                    ms=4,
                    mew=0.9,
                    zorder=6,
                )
            ax.set_yscale("log")
            ticks = [0.06, 0.08, 0.12, 0.18] if row == 0 else [0.06, 0.1, 0.2, 0.4]
            labels = [
                str(x).replace(".", ",") if lang == "ru" else str(x) for x in ticks
            ]
            ax.set_yticks(ticks, labels)
            ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_xticks([1, 4, 8, 12, 16, 20, 22] if row == 0 else [1, 4, 8, 12, 16])
            ax.margins(x=0.04, y=0.09)
    fig.supxlabel(loc("Эпоха", "Epoch"), y=0.004, fontsize=11)
    lines = [key(style, str(s)) for s, style in zip(seeds, styles)]
    lines.extend(
        [
            key("", loc("Выбор", "Best"), "*"),
            key("", loc("Остановка", "Stop"), "o", mfc="w"),
            mpl.patches.Patch(fc=".84", label=loc("Размах", "Range")),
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
    output.save(fig, "learning")


def main():
    summary = diagnostics(Path("results"))
    curves, inner = nested_runs(Path("results/ensemble"))
    summary.update(inner)
    for lang in ("ru", "en"):
        learning(curves, lang)
        target = Path("report/generated") / lang
        target.mkdir(parents=True, exist_ok=True)
        lines = []
        for name, (value, places) in summary.items():
            text = f"{value:.{places}f}"
            if lang == "ru":
                text = text.replace(".", ",")
            lines.append(rf"\newcommand{{\Tr{name}}}{{{text}}}")
        (target / "training_values.tex").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
