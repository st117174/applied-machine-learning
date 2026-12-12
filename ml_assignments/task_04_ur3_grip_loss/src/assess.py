"""One-way evaluation of a frozen rule on the two disjoint tests."""

from core import (
    R,
    S,
    average_precision_score,
    dataset,
    digest,
    json,
    np,
    pd,
    restore,
    score,
)
from sklearn.metrics import roc_auc_score, roc_curve, f1_score


def indicators(m, p, t):
    y = m.y.to_numpy()
    a = p >= t
    tn, fp, fn, tp = np.bincount(2 * y + a, minlength=4)
    gr = m.groupby("cycle").y.max()
    hit = m.loc[a & (y == 1)]
    f, r, _ = roc_curve(y, p, drop_intermediate=False)
    return dict(
        threshold=t,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        fpr=fp / (tn + fp),
        ba=(tp / (tp + fn) + tn / (tn + fp)) / 2,
        f1=f1_score(y, a, average="macro"),
        auc=roc_auc_score(y, p),
        ap=average_precision_score(y, p),
        at2=r[f <= 0.02].max(),
        cycles_hit=hit.cycle.nunique(),
        cycles_false=m.loc[a & m.cycle.isin(gr[gr == 0].index)].cycle.nunique(),
        runs_hit=hit.series.nunique(),
        positive_groups=gr.sum(),
        negative_groups=(gr == 0).sum(),
        runs=m.loc[y == 1, "series"].nunique(),
    )


def bootstrap(m, p, t, draws):
    """Reuse a common matrix of group multiplicities. Collapse ties before integrating."""
    order = np.argsort(-p)
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    y = m.y.to_numpy()[order]
    g = np.unique(m.cycle, return_inverse=True)[1][order]
    selected = p[order][starts] >= t
    out = []
    for mult in np.array_split(draws, 25):
        w = mult[:, g]
        pos = np.add.reduceat(w * y, starts, axis=1)
        neg = np.add.reduceat(w * (1 - y), starts, axis=1)
        a, b = pos.cumsum(axis=1), neg.cumsum(axis=1)
        P, N = a[:, -1], b[:, -1]
        ap = (a * pos / np.maximum(a + b, 1)).sum(axis=1) / P
        rec = pos[:, selected].sum(axis=1) / P
        fpr = neg[:, selected].sum(axis=1) / N
        cap = np.where(b <= 0.02 * N[:, None], a, 0).max(axis=1) / P
        out.append(np.c_[ap, rec, fpr, cap])
    return np.vstack(out)


def intervals(matrix):
    limits = np.quantile(matrix, [0.025, 0.975], axis=0)
    return {
        f"{x}_{b}": limits[i, j]
        for i, b in enumerate(["lo", "hi"])
        for j, x in enumerate(["ap", "recall", "fpr", "at2"])
    }


def assess():
    assert digest(R / "freeze.json") == (R / "freeze.sha256").read_text().split()[0]
    spec = json.loads((R / "freeze.json").read_text())
    assert all(digest(p) == h for p, h in spec["files"].items())
    x, y, m = dataset()
    probs = m.copy()
    full = m[["Num", "part", "y"]].copy()
    cuts = {}
    for k, item in spec["models"].items():
        ps = []
        for seed in S:
            net, pipe = restore(f"{k}_{seed}", item["config"], item["dim"], seed)
            p = np.empty(len(y))
            for part in "234CIT":
                mask = m.part.eq(part)
                p[mask] = score(net, pipe.transform(x[mask]))
            full[f"{k}_{seed}"] = p
            ps.append(p)
        probs[k] = np.mean(ps, axis=0)
        cuts[k] = item["thresholds"]
    probs["Prior"] = spec["prior"]
    cuts["Prior"] = {"0.02": 0.5}
    probs.to_csv(R / "predictions.csv", index=False)
    full.to_csv(
        R / "members.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    metrics, paired, sensitivity, individual, omissions, subsets = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, part in enumerate("CIT"):
        test = m.part.eq(part)
        b = m[test]
        g = b.groupby("cycle").y.max().to_numpy()
        rng = np.random.default_rng(9024 + i)
        draws = np.zeros((2000, len(g)), int)
        for group in [g == 0, g == 1]:
            n = group.sum()
            draws[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=2000)
        matrices = {}
        for k, rules in cuts.items():
            p = probs.loc[test, k].to_numpy()
            key = dict(part=part, model=k)
            for budget, t in rules.items():
                row = dict(**key, **indicators(b, p, t))
                sensitivity.append({**row, "budget": budget})
                if budget == "0.02":
                    matrices[k] = bootstrap(b, p, t, draws)
                    metrics.append({**row, **intervals(matrices[k])})
            if k == "Prior":
                continue
            for seed in S:
                sc = full.loc[test, f"{k}_{seed}"].to_numpy()
                row = indicators(b, sc, spec["models"][k]["individual"][str(seed)])
                individual.append(dict(**key, seed=seed, **row))
            for value in b.cycle.unique():
                keep = b.cycle.ne(value).to_numpy()
                omissions.append(
                    dict(
                        **key,
                        omitted=value,
                        **indicators(b[keep], p[keep], rules["0.02"]),
                    )
                )
            for name, keep in {
                "complete": b.missing.eq(0),
                "no_boundary": b.cycle.ne(105),
                "unique_ids": ~b.cycle.isin(
                    json.loads((R / "audit.json").read_text())["reused"]
                ),
                "second_only": b.Num.ge(2870),
            }.items():
                if b.loc[keep, "y"].nunique() == 2:
                    subsets.append(
                        dict(
                            **key,
                            subset=name,
                            **indicators(b[keep], p[keep], rules["0.02"]),
                        )
                    )
        for k in ["LR", "Raw", "HGB", "LRX", "NoT"]:
            paired.append(
                dict(
                    part=part,
                    contrast="MLP-" + k,
                    **intervals(matrices["MLP"] - matrices[k]),
                )
            )
    for rows, name in [
        (metrics, "metrics"),
        (sensitivity, "thresholds"),
        (paired, "paired"),
        (individual, "individual"),
        (omissions, "leave_one_out"),
        (subsets, "subsets"),
    ]:
        pd.DataFrame(rows).to_csv(R / (name + ".csv"), index=False)
    print(
        pd.DataFrame(metrics)[
            ["part", "model", "tp", "fn", "fp", "tn", "recall", "fpr", "ap", "at2"]
        ].to_string(index=False)
    )
