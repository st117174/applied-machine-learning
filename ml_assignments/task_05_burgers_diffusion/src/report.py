"""Typeset empirical means and matched fields without overwriting sensor values."""

import numpy as np
from reporting import read, build, panels, OUT
from fields import DX, DT, N, T


def render(e):
    f, t = e.fmt, e.tr
    series = read("correction_runs")
    e.values.update(
        CorrectionTime=f(series.cpu.sum(), 1),
        CorrectionPeak=f(series.peak_mib.max(), 1),
    )
    hist2 = read("correction_history").query("not trial")
    fig, ax = panels(3, height=2.25)
    for axis, key, title in zip(
        ax,
        ["ddpm", "cnn", "blind"],
        ["DDPM", "CNN", t("Без канала маски", "Mask channel off")],
    ):
        a = hist2[hist2.model == key]
        axis.semilogy(a.epoch, a.train, "k-", label=t("Обучение", "Training"))
        axis.semilogy(a.epoch, a.valid, "k--", label=t("Проверка", "Validation"))
        axis.plot(a.epoch.iloc[-1], a.valid.iloc[-1], "kx")
        axis.set(xlabel=t("Эпоха", "Epoch"), title=title)
    ax[0].set_ylabel(t("Средний квадрат ошибки", "Mean squared error"))
    ax[0].legend()
    e.save(fig, "correction")
    cr = read("correction_errors")
    fig, ax = panels(2, height=3.0)
    for axis, key, title in zip(
        ax, ["rmse", "pde"], ["RMSE", t("Невязка", "Residual")]
    ):
        for method, linestyle, caption in [
            ("physical", "k:o", t("Без сети", "Physics only")),
            ("ddpm", "k-s", "DDPM"),
            ("cnn", "k--^", "CNN"),
            ("blind", "k-.x", t("Канал выключен", "Mask channel off")),
        ]:
            a = cr[(cr.model == method) & (cr.draw >= 0)].groupby("density")[key].mean()
            axis.plot(a.index, a.values, linestyle, label=caption, markersize=4)
        axis.set(
            xticks=[5, 10],
            xlim=[4.5, 10.5],
            xlabel=t("Открытые узлы, %", "Observed nodes, %"),
            ylabel=title,
        )
    ax[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(-.05, 1.03), ncol=2)
    e.save(fig, "correction_density")
    d = np.load(OUT / "fields.npz")
    predictions = np.load(OUT / "predictions.npz")
    runs = read("runs")
    hist = read("history").query("not trial")
    raw = read("errors")
    single = raw.query("draw>=0")
    average = raw.query("draw<0")
    ranks = (
        single.query("model=='ddpm' & density==10")
        .groupby("case")
        .rmse.mean()
        .nlargest(2)
    )
    labels = {
        "ddpm": "DDPM",
        "blind": t("Без маски", "No mask"),
        "cnn": "CNN",
        "linear": t("Интерполяция", "Interpolation"),
        "truth": t("Эталон", "Reference"),
    }
    e.values.update(
        TotalCPU=f(runs.cpu.sum(), 1),
        Peak=f(runs.peak_mib.max(), 1),
        Refine=f(d["fine_error"].max() * 1e5, 2),
        Scale=f(runs.scale.iloc[-1], 4),
    )
    e.rows(
        "runs",
        [
            [
                labels[s.model],
                s.parameters,
                s.best,
                s.stop,
                s.steps,
                f(s.loss, 4),
                f(s.seconds, 2),
                f(s.cpu, 2),
                f(s.peak_mib, 1),
            ]
            for s in runs[~runs.trial].itertuples()
        ],
    )
    e.rows(
        "pilot",
        [
            [labels[s.model], s.stop, s.steps, f(s.loss, 3), f(s.cpu, 2)]
            for s in runs[runs.trial].itertuples()
        ],
    )

    def means(frame, key, p):
        return frame[(frame.model == key) & (frame.density == p)].mean(
            numeric_only=True
        )

    table = []
    for p in (5, 10):
        for key in ["linear", "cnn", "ddpm", "blind", "truth"]:
            v = means(single, key, p)
            w = means(average, key, p)
            table.append(
                [
                    p,
                    labels[key],
                    f(v.rmse, 4),
                    f(v.hidden, 4),
                    f(v.sensor, 4),
                    f(v.pde, 4),
                    f(v.spread, 4),
                    f(w.rmse, 4),
                ]
            )
    e.rows("accuracy", table)
    fig, ax = panels(3, height=2.2, sharey=True)
    for b, (key, h) in zip(ax, hist.groupby("model", sort=False)):
        b.plot(h.epoch, h.train, "k-", label=t("Обучение", "Train"))
        b.plot(h.epoch, h.valid, "k--", label=t("Проверка", "Validation"))
        b.axvline(h.epoch.max(), color=".3", ls=":", lw=0.9)
        b.scatter(h.epoch.iloc[-1], h.valid.iloc[-1], s=18, marker="x", c="k")
        b.set(xlabel=t("Эпоха", "Epoch"), yscale="log", title=labels[key])
    ax[0].set_ylabel(t("Средний квадрат ошибки", "Mean squared error"))
    ax[0].legend()
    e.save(fig, "training")
    fig, ax = panels(3, height=2.55)
    for b, col, title in zip(
        ax,
        ["rmse", "sensor", "pde"],
        [
            t("Ошибка поля", "Field RMSE"),
            t("Ошибка на датчиках", "Sensor RMSE"),
            t("Невязка", "Residual"),
        ],
    ):
        for key, style in zip(
            ["ddpm", "blind", "cnn", "linear"], ["ko-", "ks--", "k^:", "kD-."]
        ):
            b.plot(
                [5, 10],
                [means(single, key, p)[col] for p in (5, 10)],
                style,
                ms=4,
                mfc="k" if key == "ddpm" else "white",
                label=labels[key],
            )
        b.set(
            xticks=[5, 10],
            xlim=(4, 11),
            title=title,
            xlabel=t("Измерено, %", "Observed, %"),
        )
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.077, right=0.985, wspace=0.4, top=0.75, bottom=0.22)
    ax[1].legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        bbox_transform=fig.transFigure,
        columnspacing=1.2,
    )
    e.save(fig, "ablation")
    extent = (-DX / 2, 2 * np.pi - DX / 2, -DT / 2, (T - 0.5) * DT)

    def plot_fields(axes, fields, names, limit, points):
        for b, z, title in zip(axes.flat, fields, names):
            if z is None:
                rows, cols = np.where(points)
                im = b.scatter(
                    cols * DX,
                    rows * DT,
                    c=fields[0][points],
                    s=15,
                    cmap="Greys",
                    vmin=-limit,
                    vmax=limit,
                    lw=0.4,
                    edgecolors="k",
                )
                b.axis(extent)
            else:
                im = b.imshow(
                    z,
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                    cmap="Greys",
                    vmin=-limit,
                    vmax=limit,
                    interpolation="nearest",
                )
            b.set(
                xlabel="$x$",
                ylabel="$t$",
                title=title,
                xticks=[0, 2, 4, 6],
                yticks=[0, 0.5, 1, 1.5],
            )
        fig.colorbar(im, ax=axes.ravel().tolist(), label="$u$", shrink=0.75)

    case = 0
    fields = [
        d["u"][170],
        None,
        predictions["ddpm10"][0, case],
        predictions["cnn10"][0, case],
    ]
    fig, ax = panels(2, rows=2, height=4.25)
    plot_fields(
        ax,
        fields,
        [labels["truth"], t("Датчики", "Observations"), "DDPM", "CNN"],
        max(abs(x).max() for x in fields if x is not None),
        d["masks"][1, 170],
    )
    e.save(fig, "fields")
    fig, ax = panels(3, height=2.25)
    samples = predictions["ddpm5"][:, case]
    plot_fields(
        ax,
        samples,
        [t("Реализация ", "Draw ") + str(i) for i in [1, 2, 3]],
        np.max(np.abs(samples)),
        None,
    )
    e.save(fig, "draws")
    fig, ax = panels(2, height=2.7)
    table = []
    for b, i in zip(ax, ranks.index):
        u = d["u"][i]
        v = predictions["ddpm10"][:, i - 170]
        err = abs(v.mean(0) - u)
        ti, xi = np.unravel_index(err.argmax(), err.shape)
        mask = d["masks"][1, i, ti]
        x = np.arange(N) * DX
        b.plot(x, u[ti], "k-", label=labels["truth"])
        b.plot(x, v.mean(0)[ti], "k--", label=t("Среднее", "Mean"))
        b.fill_between(x, v[:, ti].min(0), v[:, ti].max(0), color=".8")
        b.scatter(x[mask], u[ti, mask], s=16, c="k")
        b.set(xlabel="$x$", ylabel="$u$", title=f"{i}, $t={ti * DT:.1f}$")
        b.legend(loc="best")
        table.append(
            [
                i,
                f(ranks.loc[i], 4),
                f(ti * DT, 1),
                f(xi * DX, 2),
                f(u[ti, xi]),
                f(v[:, ti, xi].mean()),
                int(mask.sum()),
                f(err.max(), 3),
            ]
        )
    e.rows("cases", table)
    e.save(fig, "cases")


if __name__ == "__main__":
    build(render)
