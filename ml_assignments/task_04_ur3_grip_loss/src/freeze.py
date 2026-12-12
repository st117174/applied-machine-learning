"""Fit on D and set thresholds on C. No predictions for I or T in this module."""

from core import (
    BASE,
    Path,
    R,
    S,
    W,
    average_precision_score,
    dataset,
    digest,
    fit,
    json,
    np,
    pd,
    pipeline,
    retain,
    save,
    score,
)
import develop as d
from sklearn.metrics import roc_auc_score, log_loss, balanced_accuracy_score

BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.1)


def cutpoints(scores, y):
    neg = np.sort(scores[y == 0])[::-1]
    return {
        **{str(q): np.nextafter(neg[int(q * len(neg))], np.inf) for q in BUDGETS},
        "half": 0.5,
    }


def controls():
    rec = []
    a = np.random.default_rng(202612)
    x = a.uniform(-1, 1, (4200, 2))
    t = (np.sum(x * x, axis=1) < 0.64).astype(int)
    cfg = dict(BASE, activation="tanh")
    for shuffled in [False, True]:
        y = t.copy()
        if shuffled:
            for block in np.split(y, [2400, 3200]):
                a.shuffle(block)
        pipe = pipeline(cfg)
        xx = pipe.fit_transform(x[:2400])
        v = pipe.transform(x[2400:3200])
        z = pipe.transform(x[3200:])
        for seed in S:
            name = "permuted" if shuffled else "circle"
            net, stats, hist = fit(cfg, xx, y[:2400], seed, (v, y[2400:3200]))
            k = dict(config=name, fold=-1, seed=seed)
            d.history.extend([{**k, **h} for h in hist])
            p = score(net, z)
            truth = y[3200:]
            d.records.append({**k, **stats, "ap": average_precision_score(truth, p)})
            for kind, sc in [("MLP", p), ("Prior", np.full(len(p), y[:2400].mean()))]:
                rec.append(
                    dict(
                        config=name,
                        model=kind,
                        seed=seed,
                        bce=log_loss(truth, sc),
                        ba=balanced_accuracy_score(truth, sc >= 0.5),
                        auc=roc_auc_score(truth, sc),
                        ap=average_precision_score(truth, sc),
                    )
                )
    pd.DataFrame(rec).to_csv(R / "controls.csv", index=False)


def prepare():
    selected = json.loads((R / "selection.json").read_text())["winners"]
    models = {k: d.configs[v] for k, v in selected.items()}
    models["Raw"] = dict(models["MLP"], features="raw")
    models["NoT"] = dict(models["MLP"], features="omit_" + models["MLP"]["features"])
    controls()
    d.evaluate("permuted_D", models["MLP"], S, shuffle=True)
    for k, c in models.items():
        name = "finalist" if k == "MLP" else "cv_" + k
        d.evaluate(name, c, S, keep=True)
        if k != "NoT":
            for split in [313, 617]:
                d.evaluate(f"{name}_{split}", c, S, d.M[str(split)].to_numpy())
    d.dump()
    x, y, m = dataset()
    cal = m.part.eq("C").to_numpy()
    lock = {}
    for k, c in models.items():
        name = "finalist" if k == "MLP" else "cv_" + k
        stats = pd.DataFrame(d.records)
        ns = stats[stats.config == name].groupby("seed").chosen.median()
        ps, epochs, individual = [], [], {}
        for seed in S:
            pipe = pipeline(c)
            xx = pipe.fit_transform(d.X)
            net, info, hist = fit(c, xx, d.Y, seed, epochs=int(ns.loc[seed]))
            key = dict(config="refit_" + k, fold=0, seed=seed)
            d.history.extend([{**key, **h} for h in hist])
            d.records.append({**key, **info, "ap": np.nan})
            retain(f"{k}_{seed}", net, pipe)
            p = score(net, pipe.transform(x[cal]))
            individual[str(seed)] = cutpoints(p, y[cal])["0.02"]
            ps.append(p)
            epochs.append(info["chosen"])
        lock[k] = dict(
            config=c,
            dim=xx.shape[1],
            seeds=S,
            epochs=epochs,
            thresholds=cutpoints(np.mean(ps, axis=0), y[cal]),
            individual=individual,
        )
    d.dump()
    save(
        "freeze.json",
        dict(
            models=lock,
            prior=d.Y.mean(),
            files={
                str(p): digest(p)
                for p in [
                    Path("PROTOCOL.md"),
                    Path("ADDENDA.md"),
                    R / "selection.json",
                    R / "split.csv",
                    *sorted(W.glob("*")),
                ]
            },
        ),
    )
    (R / "freeze.sha256").write_text(
        digest(R / "freeze.json") + "  results/freeze.json\n"
    )
    print("Specifications and thresholds frozen", digest(R / "freeze.json"), flush=True)
