"""Figures and tables for the radar study."""

import numpy as np
from reporting import build, panels, read


def render(e):
    f, t = e.fmt, e.tr
    sp = read("spectrum")
    rec = read("reconstruction")
    fa = read("factors")
    st = read("stability").query("split>0")
    v = read("loadings").query("split==0 & k==5")
    c = read("clusters")
    d = read("distances")
    a = read("assignments")
    g = read("labels")
    sep = read("separation").groupby("pc").mean()
    s = sp[sp["mode"] == "scale"].groupby("k").mean(numeric_only=True)
    e.values.update(
        Share=f(s.total.loc[2] * 100, 1),
        Third=f(sep.eta2.loc[3]),
        LabelShare=f(100 * sep.between[:2].sum() / sep.between.sum(), 1),
        Noise=f(c.set_index("name").loc["D50", "noise"] / 351 * 100, 1),
    )
    fig, ax = panels(3, height=2.3)
    table = []
    for mode, label, line in [
        ("center", t("Центр.", "Centred"), "k-"),
        ("scale", t("Станд.", "Scaled"), "k--"),
        ("binary", t("С парой 1", "With pair 1"), "k:"),
    ]:
        u = sp[sp["mode"] == mode].groupby("k").mean(numeric_only=True)
        r = rec[rec["mode"] == mode].groupby("k")
        if mode != "binary":
            for j, col in enumerate(["share", "total"]):
                ax[j].plot(u.index, u[col], line, label=label)
        ax[2].plot([2, 5, 10], r.test.mean(), line, marker="o", ms=3, mfc="white", label=label)
        for k, b in r:
            table.append(
                [
                    label,
                    k,
                    f(u.total[k]),
                    f(b.train.mean(), 4),
                    f(b.test.mean(), 4),
                    f(b.test.std(), 4),
                ]
            )
    e.rows("pca", table)
    for b, title in zip(
        ax,
        [
            t("Доля дисперсии", "Variance share"),
            t("Суммарная доля", "Cumulative share"),
            t("Ошибка на проверке", "Held-out RMSE"),
        ],
    ):
        b.set(
            xlabel=t("Число компонент", "Components")
            if b != ax[0]
            else t("Номер компоненты", "Component index"),
            title=title,
        )
    ax[0].legend()
    ax[2].set_xticks([2, 5, 10])
    ax[2].legend()
    e.save(fig, "spectrum")
    table = []
    for k, b in fa.groupby("k"):
        table.append(
            [k, f(b.train.mean(), 2), f(b.test.mean(), 2), f(b.test.std(), 2)]
            + [f(st.query("k==@k & method==@m").overlap.mean()) for m in ["PCA", "FA"]]
        )
    e.rows("fa", table)
    fig, ax = panels(2, height=4.2, rows=2, sharex=True)
    for b, field, name in zip(
        ax.flat, ["pc1", "pc2", "fa1", "fa2"], ["PCA 1", "PCA 2", "FA 1", "FA 2"]
    ):
        for kind, line in [("Re", "ko-"), ("Im", "ks--")]:
            w = v[v.channel == kind]
            b.plot(w.pair, w[field], line, ms=3, label=kind, mfc="k" if kind == "Re" else "white")
        b.axhline(0, lw=0.5, c=".5")
        b.set(
            xticks=range(1, 18, 2),
            xlim=(0.5, 17.5),
            title=name,
            ylabel=t("Коэффициент", "Coefficient"),
        )
        b.axvspan(0.5, 1.5, color=".9")
    for b in ax[1]:
        b.set_xlabel(t("Номер пары", "Pair index"))
    e.save(fig, "pairs")
    fig, ax = panels(1, height=1.55)
    im = ax.imshow(
        np.array([v[f"fa{i}"] for i in range(1, 6)] + [v.noise]),
        aspect="auto",
        cmap="Greys",
        vmin=-1,
        vmax=1,
    )
    ax.set(
        yticks=range(6),
        yticklabels=["1", "2", "3", "4", "5", t("Шум", "Noise")],
        xticks=np.arange(16) * 2 + 0.5,
        xticklabels=range(2, 18),
        xlabel=t("Номер пары, слева Re, справа Im", "Pair index, Re left and Im right"),
    )
    fig.colorbar(im, ax=ax, shrink=0.9)
    e.save(fig, "noise")
    fig, ax = panels(height=2.15)
    ax[0].plot(np.arange(1, 351), d.ward.dropna(), "k-")
    ax[0].set(
        xlabel=t("Номер слияния", "Merge index"), ylabel=t("Расстояние Уорда", "Ward distance")
    )
    ax[1].plot(np.arange(1, 352), d.neighbor, "k-")
    for r in c.query("method=='DBSCAN'").itertuples():
        ax[1].axhline(r.param, c=".4", ls=":", lw=0.8)
    ax[1].set(
        xlabel=t("Порядковый номер", "Rank"),
        ylabel=t("Радиус для 10 точек", "Radius for ten points"),
    )
    e.save(fig, "distances")
    e.rows(
        "clusters",
        [
            [
                r.name if r.method != "DBSCAN" else r.name + " (" + f(r.param, 2) + ")",
                r.sizes,
                r.noise,
                f(r.silhouette),
                f(r.db),
                f(r.ari),
                f(r.sd),
            ]
            for r in c.itertuples()
        ],
    )
    fig, ax = panels(2, rows=2, height=4.5, sharex=True, sharey=True)
    from experiment import data

    for b, name in zip(ax.flat, c[c.chosen].name.tolist() + ["labels"]):
        y = a[name] if name != "labels" else data()[34]
        for j, key in enumerate(sorted(set(y))):
            mask = y == key
            b.scatter(
                a.x[mask],
                a.y[mask],
                marker="x" if key == -1 else "os^Dv"[j],
                s=9,
                lw=0.5,
                label=t("шум", "noise") if key == -1 else str(key),
                **(
                    {"color": ".6" if key == -1 else str(0.12 * j)}
                    if key == -1 or j % 2 == 0
                    else {"facecolors": "none", "edgecolors": "k"}
                ),
            )
        b.set_title(name if name != "labels" else t("Классы UCI", "UCI classes"))
        b.legend(
            ncol=len(set(y)),
            loc="upper center",
            handletextpad=0.1,
            columnspacing=0.6,
            markerscale=1.4,
        )
        b.set_ylim(-10, 12)
    for b in ax[1]:
        b.set_xlabel("PCA 1")
    for b in ax[:, 0]:
        b.set_ylabel("PCA 2")
    e.save(fig, "plane")
    e.rows(
        "classes",
        [
            [r.name, r.cluster, r.good, r.bad, f(r.ari)]
            for r in g[g.name.isin(c[c.chosen].name)].itertuples()
        ],
    )
    fig, ax = panels(height=1.95)
    for b, col, title in zip(
        ax,
        ["eta2", "between"],
        [
            t("Доля между классами", "Between-class fraction"),
            t("Сумма квадратов", "Between-class sum of squares"),
        ],
    ):
        b.bar(sep.index, sep[col], color=".25")
        b.set(xlabel=t("Номер компоненты", "Component index"), title=title)
    e.save(fig, "contrast")


if __name__ == "__main__":
    build(render)
