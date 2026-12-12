"""Build tables, temporal traces and model diagnostics from stored outputs."""

import json
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve
from dataset import dataset, OUT
from reporting import build, panels, read


def render(e):
    f, t = e.fmt, e.tr
    extra = json.loads((OUT / "group_selection.json").read_text())
    e.values.update(GroupTime=f(extra["elapsed"], 1))
    fig, ax = panels(2, height=2.35)
    hist = read("group_history")
    runs = read("group_runs").query("fold == -1")
    for axis, kind, title in zip(
        ax, ["train", "valid"], [t("Обучение", "Training"), t("Проверка", "Validation")]
    ):
        for run, style in zip(
            runs.itertuples(), ["-", "--", "-.", ":", (0, (4, 2, 1, 2, 1, 2))]
        ):
            block = hist.loc[hist.key == run.key]
            axis.plot(
                block.epoch,
                block[kind],
                lw=1,
                ls=style,
                color="0.2",
                label=str(run.seed),
            )
            axis.scatter(run.best, block[kind].iloc[run.best - 1], s=13, color="black")
            axis.scatter(
                run.stop, block[kind].iloc[-1], s=15, color="black", marker="x"
            )
        axis.set(xlabel=t("Эпоха", "Epoch"), ylabel=t("Потери", "Loss"), title=title)
    ax[0].legend(ncol=2, fontsize=7)
    e.save(fig, "selected")
    cfg = json.loads((OUT / "selection.json").read_text())
    r, h, mt, p, control = [
        read(k) for k in ["runs", "history", "metrics", "predictions", "controls"]
    ]
    df, x, y, parts = dataset()
    types = ["logit", "boost", "mlp", "runner", "rms"]
    titles = [t("Логит", "Logistic"), t("Бустинг", "Boosting"), "MLP", "SGD", "MLP+I"]
    labels = dict(zip(types, titles))
    names = dict(
        zip(
            parts,
            [
                t("Обучение", "Training"),
                t("Проверка", "Validation"),
                t("Интерполяция", "Interpolation"),
                t("Перенос", "Transfer"),
            ],
        )
    )
    first = r[(r.seed == 424) & ~r.extra]
    main = r[(r.name == cfg["winner"]) & ~r.extra]
    e.values.update(
        Elapsed=f(cfg["elapsed"], 1),
        Trials=len(r),
        SinError=f(control.rmse[0], 4),
        Shuffle=f(control.rmse[1:].mean(), 4),
        Constant=f(control.constant[1:].mean(), 4),
    )
    e.rows(
        "parts",
        [
            [
                names[k],
                len(ids),
                df.cycle.iloc[ids].nunique(),
                int(sum(y[ids])),
                df.cycle.iloc[ids[y[ids] == 1]].nunique(),
            ]
            for k, ids in parts.items()
        ],
    )
    e.rows(
        "study",
        [
            [
                s.depth,
                s.width,
                s.parameters,
                s.act,
                s.opt,
                "$10^{" + str(round(np.log10(s.lr))) + "}$",
                s.batch,
                "$10^{" + str(round(np.log10(s.wd))) + "}$" if s.wd else "0",
                str(s.best) + "/" + str(s.stop),
                f(s.seconds, 2),
                f(s.loss, 2),
                f(s.ap),
            ]
            for s in first.itertuples()
        ],
    )
    rows = []
    for name in types:
        m = mt[mt.model == name].set_index("part")
        if name in cfg["seconds"]:
            par, epochs, time = (
                (20 if name == "logit" else "—"),
                "—",
                cfg["seconds"][name],
            )
        else:
            group = r[
                (
                    r.name
                    == (
                        cfg["winner"]
                        if name != "runner"
                        else next(k for k in cfg["leaders"] if k != cfg["winner"])
                    )
                )
                & (r.extra == (name == "rms"))
            ]
            par, epochs, time = (
                int(group.parameters.iloc[0]),
                str(group.stop.min()) + "--" + str(group.stop.max()),
                group.seconds.sum(),
            )
        rows.append(
            [labels[name], par, epochs, f(time, 3)]
            + [f(m.ap[k]) for k in ["valid", "test", "late"]]
        )
    e.rows("summary", rows)
    e.rows(
        "matrices",
        [
            [
                labels[key],
                names[part],
                f(s.cut),
                s.tn,
                s.fp,
                s.fn,
                s.tp,
                f(s.balanced),
                f(s.macro),
                f(s.roc),
                f(s.pr),
            ]
            for part in ["test", "late"]
            for key in types
            for s in mt[(mt.model == key) & (mt.part == part)].itertuples()
        ],
    )
    e.rows(
        "init",
        [
            [
                s.seed,
                s.best,
                s.stop,
                f(s.ap),
                f(r[(r.seed == s.seed) & r.extra].ap.iloc[0]),
                f(r[(r.seed == s.seed) & (r.name == "sgd")].ap.iloc[0]),
            ]
            for s in main.itertuples()
        ],
    )
    fig, ax = panels(3, height=3.45, rows=2, sharex="col", sharey="row")
    for j, c in enumerate([15, 67, 160]):
        a = df[df.cycle == c]
        time = (a.Timestamp - a.Timestamp.iloc[0]).dt.total_seconds()
        loss = a.grip_lost
        for b, sensor in zip(ax[:, j], ["Tool_current", "Current_J1"]):
            b.plot(time, a[sensor], c="k", lw=1)
            b.scatter(
                time[loss],
                a[sensor][loss],
                s=16,
                facecolors="white",
                edgecolors="k",
                lw=0.8,
                zorder=3,
            )
        ax[0, j].set_title(t("Цикл ", "Cycle ") + str(c))
        ax[1, j].set_xlabel(t("Время, с", "Time, s"))
    ax[0, 0].set_ylabel(t("Ток захвата, шкала UCI", "Gripper current, UCI scale"))
    ax[1, 0].set_ylabel(t("Ток J1, шкала UCI", "J1 current, UCI scale"))
    e.save(fig, "traces")
    fig, axes = panels(3, rows=3, height=5.8)
    for b, col, title in zip(
        axes.flat,
        ["width", "depth", "parameters", "act", "lr", "batch", "wd", "opt", "width"],
        [
            t("Ширина", "Width"),
            t("Глубина", "Depth"),
            t("Параметры", "Parameters"),
            t("Активация", "Activation"),
            t("Шаг", "Learning rate"),
            t("Пакет", "Batch size"),
            t("Штраф", "Penalty"),
            t("Оптимизатор", "Optimiser"),
            t("Эпоха минимума", "Best epoch"),
        ],
    ):
        a = first[
            (first.name == "base") | (first[col] != first[col].iloc[0])
        ].sort_values(col)
        if col == "parameters":
            a = a[(a.width != 32) | (a.name == "base")].sort_values(col)
        vals = a[col].tolist()
        xx = np.arange(len(a))
        if col in ["lr", "wd"]:
            vals = [
                "0" if v == 0 else "$10^{" + str(round(np.log10(v))) + "}$"
                for v in vals
            ]
        b.plot(xx, a.best if b is axes[-1, -1] else a.loss, "ko-", ms=3)
        if b is axes[-1, -1]:
            vals = a.width.tolist()
        b.set_title(title)
        b.set_xticks(xx, vals, rotation=35 if col == "parameters" else 0, fontsize=7.6)
    for b in axes[:, 0]:
        b.set_ylabel(t("Потери", "Loss"))
    e.save(fig, "study")
    fig, ax = panels(2, height=3.65, rows=2)
    for b, col, title in zip(
        ax.flat,
        ["train", "valid", "gradient", "weight"],
        [
            t("Потери на обучении", "Training loss"),
            t("Потери на проверке", "Validation loss"),
            t("Норма градиента", "Gradient norm"),
            t("Норма весов", "Weight norm"),
        ],
    ):
        for j, s in enumerate(main.itertuples()):
            a = h[h.key == s.key]
            b.plot(
                a.epoch,
                a[col],
                color=str(0.15 * j),
                lw=1,
                ls=["-", "--", ":", "-.", "-"][j],
                label=str(s.seed),
            )
            b.scatter(s.stop, a[col].iloc[-1], c="k", marker="x", s=14, lw=0.9)
            if col == "valid":
                b.scatter(
                    s.best,
                    a[col].iloc[s.best - 1],
                    s=16,
                    facecolors="white",
                    edgecolors="k",
                    lw=0.8,
                    zorder=4,
                )
        b.set(title=title, xlabel=t("Эпоха", "Epoch"))
    ax[1, 0].legend(ncol=2, loc="upper left", columnspacing=0.7, handlelength=1.6)
    e.save(fig, "learning")
    fig, ax = panels(2, height=1.88)
    for b, key in zip(ax, ["width256", "lr0.1"]):
        a = h[h.key == key + "_424_0"]
        b.plot(a.epoch, a.train, "k-", label=t("Обучение", "Training"))
        b.plot(a.epoch, a.valid, "k--", label=t("Проверка", "Validation"))
        b.set(
            title=(
                t("Ширина 256", "Width 256")
                if key == "width256"
                else t("Шаг 0,1", "Step size 0.1")
            ),
            xlabel=t("Эпоха", "Epoch"),
            ylabel=t("Потери", "Loss"),
        )
    ax[1].legend(loc="upper right")
    e.save(fig, "failure")
    fig, ax = panels(2, height=3.85, rows=2)
    for j, part in enumerate(["test", "late"]):
        ids = parts[part]
        for name, style in zip(["logit", "mlp", "boost"], ["k:", "k-", "k--"]):
            z = p[name].to_numpy()[ids]
            fp, tp, _ = roc_curve(y[ids], z)
            pr, re, _ = precision_recall_curve(y[ids], z)
            for k, (a, b) in enumerate([(fp, tp), (re, pr)]):
                ax[j, k].plot(a, b, style, label=labels[name])
        ax[j, 0].set(
            title=names[part] + " / ROC",
            xlabel=t("Доля ложных тревог", "False positive rate"),
            ylabel=t("Полнота", "Recall"),
        )
        ax[j, 1].set(
            title=names[part] + " / PR",
            xlabel=t("Полнота", "Recall"),
            ylabel=t("Точность", "Precision"),
        )
        ax[j, 0].legend(loc="lower right")
    e.save(fig, "curves")
    fig, ax = panels(2, height=2.05)
    for name, style in zip(["logit", "mlp"], ["k:", "k-"]):
        idx = parts["valid"]
        yv = y[idx]
        z = p[name].to_numpy()[idx]
        cut = mt.query("part=='valid' & model==@name").cut.iloc[0]
        u = np.linspace(0, 1, 401)
        for b, v in zip(
            ax, [lambda a: sum(a & (yv == 1)) / sum(yv), lambda a: sum(a & (yv == 0))]
        ):
            b.plot(u, [v(z >= q) for q in u], style, label=labels[name])
            b.scatter(cut, v(z >= cut), s=16, c="k")
            b.set_xlabel(t("Порог", "Threshold"))
    ax[0].set_ylabel(t("Полнота", "Recall"))
    ax[1].set_ylabel(t("Ложные тревоги, строк", "False positive rows"))
    ax[0].legend(loc="lower left")
    e.save(fig, "thresholds")
    fig, ax = panels(2, height=2.35)
    for b, part in zip(ax, ["test", "late"]):
        idx = parts[part]
        a = df.iloc[idx]
        speed = np.sqrt(
            (a[[f"Speed_J{i}" for i in range(6)]] ** 2).mean(axis=1)
        ).to_numpy()
        cuts = [0, 0.01, 0.1, np.inf]
        for j, name in enumerate(["logit", "mlp"]):
            err = (
                p[name].to_numpy()[idx]
                >= mt.query("part==@part & model==@name").cut.iloc[0]
            ) & (y[idx] == 0)
            rates = []
            for l, rgt in zip(cuts, cuts[1:]):
                mask = (y[idx] == 0) & (speed >= l) & (speed < rgt)
                rates.append(err[mask].mean() * 100)
            b.bar(
                np.arange(3) + j * 0.34,
                rates,
                width=0.34,
                color=[".75", ".2"][j],
                label=labels[name],
            )
        b.set(
            xticks=np.arange(3) + 0.17,
            xticklabels=["I", "II", "III"],
            xlabel=t("Режим скорости", "Speed range"),
            title=names[part],
            ylabel=t("Ложные тревоги, %", "False positives, %"),
        )
        b.legend()
    e.save(fig, "regime")


if __name__ == "__main__":
    build(render)
