"""Compare count forecasts on five repeated five-fold splits of the full 1978 sample."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from components import GRID, PLAN, candidates, refit
from data import FIELDS, OUT, read_data
from train import blocks, choose
from validation_models import EXTENSIONS, PENALTIES, RIDGE, extensions, positive

SEEDS = range(20261212, 20261217)


def tune(x, y, groups):
    """Minimise pooled validation MSE in the original count units for each family."""
    nreps = len(PLAN["seeds"])
    pred = np.full((nreps, len(y), len(GRID), 3), np.nan)
    ridge = np.full((nreps, len(y), len(RIDGE)), np.nan)
    loss = np.zeros((len(EXTENSIONS), len(PENALTIES)))
    for r, _, i, j in blocks(groups):
        assert set(groups[i]).isdisjoint(groups[j])
        train, valid = x.iloc[i], x.iloc[j]
        pred[r, j] = candidates(train, y[i], valid)
        ridge[r, j] = positive(train, y[i], valid)
        forecast = extensions(train, y[i], valid)
        loss += ((forecast - y[j, None, None]) ** 2).sum(axis=0)
    assert np.isfinite(pred).all() and np.isfinite(ridge).all()
    best, _, _, pairs = choose(y, pred)
    score = np.sqrt(np.mean((ridge - y[None, :, None]) ** 2, axis=(0, 1)))
    alpha = RIDGE[score.argmin()]
    # Profile out the second component by retaining its minimum for each first component.
    log = [
        {"model": "sum_model", "first": i, "extra": j, "rmse": pairs[i, j]}
        for i, j in enumerate(pairs.argmin(axis=1))
    ]
    log.extend(
        {"model": "positive", "penalty": k, "rmse": v} for k, v in zip(RIDGE, score, strict=True)
    )
    for h, name in enumerate(EXTENSIONS):
        for j, lam in enumerate(PENALTIES):
            log.append(
                {"model": name, "penalty": lam, "rmse": np.sqrt(loss[h, j] / (len(y) * nreps))}
            )
    return (
        best,
        alpha,
        loss.argmin(axis=1),
        int(loss.min(axis=1).argmin()),
        pd.DataFrame(log),
    )


def run(job):
    rep, k, t, s = job
    frame = read_data()
    x = frame[FIELDS]
    y = frame.C.to_numpy(float)
    g = x.agg("|".join, axis=1).to_numpy()
    assert set(g[t]).isdisjoint(g[s])
    train, valid = x.iloc[t].reset_index(drop=True), x.iloc[s]
    with threadpool_limits(limits=1):
        chosen, alpha, idx, h, log = tune(train, y[t], g[t])
        add = refit(train, y[t], chosen).predict(valid)
        pos = positive(train, y[t], valid, [alpha])[:, 0]
        out = extensions(train, y[t], valid)
    test = pd.DataFrame(
        {
            "row": s + 1,
            "repeat": rep,
            "fold": k,
            "y": y[s],
            "mean": y[t].mean(),
            "sum_model": add,
            "positive": pos,
            "first": chosen[0],
            "extra": chosen[1],
            "alpha": alpha,
        }
    )
    for j, name in enumerate(EXTENSIONS):
        test[name] = out[:, j, idx[j]]
        test[name + "_penalty"] = PENALTIES[idx[j]]
    test["selected_extension"] = test[EXTENSIONS[h]]
    test["selected_family"] = EXTENSIONS[h]
    test["average_old"] = 0.5 * (add + pos)
    return test, log.assign(repeat=rep, fold=k)


def main():
    x = read_data()[FIELDS]
    g = x.agg("|".join, axis=1).to_numpy()
    jobs = []
    for rep, seed in enumerate(SEEDS):
        splitter = GroupKFold(5, shuffle=True, random_state=seed)
        jobs.extend((rep, k, t, s) for k, (t, s) in enumerate(splitter.split(x, groups=g)))
    with ProcessPoolExecutor(max_workers=4) as executor:
        predictions, search = zip(*executor.map(run, jobs), strict=True)
    table = pd.concat(predictions).sort_values(["repeat", "row"])
    assert np.array_equal(table.row.to_numpy(), np.tile(np.arange(1, len(x) + 1), len(SEEDS)))
    assert not table.duplicated(["row", "repeat"]).any()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "validation_predictions.csv", index=False)
    pd.concat(search).to_csv(OUT / "validation_search.csv", index=False)
    print(f"Validation: {len(jobs)} outer fits, {len(table)} out-of-fold predictions per model")


if __name__ == "__main__":
    main()
