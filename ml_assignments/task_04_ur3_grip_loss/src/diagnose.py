"""Post-lock diagnostics. No changes to the chosen scoring rule."""

from core import (
    BASE,
    FIELDS,
    R,
    S,
    average_precision_score,
    dataset,
    fit,
    json,
    np,
    pd,
    pipeline,
    restore,
    score,
)
from assess import indicators
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score


def diagnose():
    x, y, m = dataset()
    d = m.part.isin(list("234")).to_numpy()
    spec = json.loads((R / "freeze.json").read_text())["models"]["MLP"]
    nets = [restore("MLP_" + str(s), spec["config"], spec["dim"], s) for s in S]
    rows = []
    for part in "CIT":
        mask = m.part.eq(part)
        xx = x[mask]
        for name, ids in {
            "observed": [],
            "temperature": list(range(6, 12)),
            "tool": [18],
            "currents": list(range(6)),
            "speed": list(range(12, 18)),
        }.items():
            b = xx.copy()
            if ids:
                b[:, ids] = np.nanmedian(x[d], axis=0)[ids]
            score_v = np.mean(
                [score(net, pipe.transform(b)) for net, pipe in nets], axis=0
            )
            rows.append(
                dict(
                    part=part,
                    masked=name,
                    positive_median=np.median(score_v[y[mask] == 1]),
                    negative_q98=np.quantile(score_v[y[mask] == 0], 0.98),
                    **indicators(m[mask], score_v, spec["thresholds"]["0.02"]),
                )
            )
    pd.DataFrame(rows).to_csv(R / "masking.csv", index=False)
    shifts = []
    for j, key in enumerate(FIELDS):
        dev = x[d, j]
        for part in "CIT":
            b = x[m.part.eq(part), j]
            b = b[np.isfinite(b)]
            shifts.append(
                dict(
                    part=part,
                    feature=key,
                    mean=b.mean(),
                    train_mean=np.nanmean(dev),
                    smd=(b.mean() - np.nanmean(dev)) / np.nanstd(dev),
                    outside=np.mean((b < np.nanmin(dev)) | (b > np.nanmax(dev))),
                )
            )
    pd.DataFrame(shifts).to_csv(R / "shift.csv", index=False)
    # Replications of the negative control use the same synthetic features.
    a = np.random.default_rng(202612)
    xx = a.uniform(-1, 1, (4200, 2))
    t = (np.sum(xx * xx, axis=1) < 0.64).astype(int)
    cfg = dict(BASE, activation="tanh")
    pipe = pipeline(cfg)
    train = pipe.fit_transform(xx[:2400])
    valid = pipe.transform(xx[2400:3200])
    test = pipe.transform(xx[3200:])
    rec, logs = [], []
    for k in range(50):
        rng = np.random.default_rng(9100 + k)
        b = t.copy()
        for section in np.split(b, [2400, 3200]):
            rng.shuffle(section)
        seed = S[k % 5]
        model, st, hist = fit(cfg, train, b[:2400], seed, (valid, b[2400:3200]))
        p = score(model, test)
        rec.append(
            dict(
                permutation=9100 + k,
                seed=seed,
                **st,
                ba=balanced_accuracy_score(b[3200:], p >= 0.5),
                ap=average_precision_score(b[3200:], p),
                auc=roc_auc_score(b[3200:], p),
                bce=log_loss(b[3200:], p),
            )
        )
        logs.extend([dict(permutation=9100 + k, seed=seed, **item) for item in hist])
    pd.DataFrame(rec).to_csv(R / "null.csv", index=False)
    pd.DataFrame(logs).to_csv(
        R / "null_history.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
