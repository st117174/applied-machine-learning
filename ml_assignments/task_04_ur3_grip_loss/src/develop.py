"""Only development groups enter candidate comparisons."""

from core import (
    BASE,
    R,
    S,
    W,
    average_precision_score,
    dataset,
    fit,
    np,
    pd,
    pipeline,
    retain,
    save,
    score,
    time,
)


def start():
    global X, Y, M, folds, history, records, configs, ranking, dev_preds, t0
    t0 = time.perf_counter()
    W.mkdir(exist_ok=True, parents=True)
    x, y, m = dataset(True)
    d = m.part.isin(list("234"))
    X, Y, M = x[d], y[d], m[d].reset_index(drop=True)
    folds = M.part.astype(int).to_numpy()
    history, records, configs, ranking, dev_preds = [], [], {}, [], []


def evaluate(tag, c, seeds=S[:2], blocks=None, keep=False, shuffle=False):
    blocks = folds if blocks is None else blocks
    configs[tag] = c
    A = []
    for f in np.unique(blocks):
        v = blocks == f
        pipe = pipeline(c)
        x = pipe.fit_transform(X[~v])
        z = pipe.transform(X[v])
        yy = Y[~v].copy()
        if shuffle:
            np.random.default_rng(705 + f).shuffle(yy)
        ps = []
        for seed in seeds:
            key = dict(config=tag, fold=f, seed=seed)
            net, stats, hist = fit(c, x, yy, seed, (z, Y[v]))
            p = score(net, z)
            ps.append(p)
            history.extend([{**key, **h} for h in hist])
            records.append({**key, **stats, "ap": average_precision_score(Y[v], p)})
            if keep:
                retain(f"{tag}_{f}_{seed}", net, pipe)
        avg = np.mean(ps, axis=0)
        A.append(average_precision_score(Y[v], avg))
        dev_preds.append(
            pd.DataFrame(dict(Num=M.Num[v], config=tag, fold=f, y=Y[v], score=avg))
        )
    ranking.append(
        dict(
            config=tag,
            model=c["model"],
            features=c["features"],
            balance=c["balance"],
            seeds=len(seeds),
            ap=np.mean(A),
            minimum=min(A),
            maximum=max(A),
        )
    )
    print(tag, np.round(A, 4), "mean", round(np.mean(A), 5), flush=True)
    return np.mean(A)


def dump():
    save("configs.json", configs)
    pd.DataFrame(records).to_csv(R / "fits.csv", index=False)
    pd.DataFrame(ranking).to_csv(R / "ranking.csv", index=False)
    pd.DataFrame(history).to_csv(
        R / "history.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.concat(dev_preds).to_csv(
        R / "dev_predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def screen():
    grid = dict(
        width=[8, 16, 32, 64, 128, 256],
        depth=[1, 2, 3, 4],
        activation=["ReLU", "tanh"],
        optimizer=["Adam", "SGD"],
        lr=[0.00003, 0.0003, 0.003, 0.03, 0.3],
        batch=[16, 64, 256],
        l2=[0.0, 0.0001, 0.001, 0.01],
    )
    scores = {"base": evaluate("base", BASE)}
    rows = []
    for factor, levels in grid.items():
        for level in levels:
            tag = "base"
            if level != BASE[factor]:
                tag = (
                    f"{factor}_{level}" if (factor, level) != ("lr", 0.3) else "lr_high"
                )
                scores[tag] = evaluate(tag, {**BASE, factor: level})
            rows.extend(
                [
                    dict(**r, factor=factor, level=level)
                    for r in records
                    if r["config"] == tag
                ]
            )
    pd.DataFrame(rows).to_csv(R / "screen.csv", index=False)
    dump()
    return max(scores, key=scores.get)
