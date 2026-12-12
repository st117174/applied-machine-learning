"""Fit and choose variance-weighted linear models using the same profile blocks."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from components import (
    GRID,
    PLAN,
    TARGETS,
    encoding,
    independent_columns,
    indicators,
    matrix,
    normal_equations,
    refit,
    responses,
    solve,
    terms,
)
from data import FIELDS, OUT, ROOT, partitions, read_data, save_json
from train import blocks, choose, digest

POWERS = (0.0, 0.5, 1.0)
DESIGNS = PLAN["designs"] + ["levels", "level_pairs"]
ALL = list(product(DESIGNS, PLAN["penalties"]))
FAMILIES = ("original", "weighted", "direct")


def weights(x, y):
    """Shrink class variances towards the training variance by 15 degrees of freedom."""
    total = np.var(y, ddof=1)
    if total == 0:
        return np.ones((len(POWERS), len(y)))
    v = np.empty(len(y))
    groups = x.zurich.to_numpy()
    for key in np.unique(groups):
        idx = groups == key
        v[idx] = (((y[idx] - np.mean(y[idx])) ** 2).sum() + 15 * total) / (idx.sum() - 1 + 15)
    values = v[None, :] ** (-np.array(POWERS)[:, None])
    return values / values.mean(axis=1, keepdims=True)


def validation(x, y, valid):
    encoder = encoding(x)
    a = indicators(x, encoder)
    b = indicators(valid, encoder)
    w = weights(x, y)
    target = responses(y)
    out = np.empty((len(w), len(valid), len(GRID), 3))
    extra = np.empty((len(w), len(valid), len(ALL) - len(GRID)))
    for k, design in enumerate(DESIGNS):
        columns = terms(a, design)
        names = list(independent_columns(columns))
        t = matrix(columns, names, len(x))
        v = matrix(terms(b, design), names, len(valid))
        expanded = design in ("levels", "level_pairs")
        rhs = target[:, 2:] if expanded else target
        for j, weight in enumerate(w):
            gram, scores, scale = normal_equations(t, rhs, weight)
            for l, lam in enumerate(PLAN["penalties"]):
                h = k * len(PLAN["penalties"]) + l
                coef = solve(
                    gram, scores, scale, lam, [False] if expanded else [True, False, False]
                )
                if expanded:
                    extra[j, :, h - len(GRID)] = (v @ coef)[:, 0]
                else:
                    out[j, :, h] = v @ coef
    return out, extra


def tune(x, y, groups):
    shape = (len(POWERS), len(PLAN["seeds"]), len(y))
    pred = np.full((*shape, len(GRID), 3), np.nan)
    ext = np.full((*shape, len(ALL) - len(GRID)), np.nan)
    for rep, _, a, b in blocks(groups):
        pred[:, rep, b], ext[:, rep, b] = validation(x.iloc[a], y[a], x.iloc[b])
    assert np.isfinite(pred).all() and np.isfinite(ext).all()
    summary = []
    for j, power in enumerate(POWERS):
        (u, v, _), _, _, pairs = choose(y, pred[j])
        direct = np.concatenate((pred[j, :, :, :, 2], ext[j]), axis=-1)
        loss = np.sqrt(np.mean((direct - y[None, :, None]) ** 2, axis=(0, 1)))
        k = int(loss.argmin())
        summary.append(
            dict(power=power, first=u, extra=v, count=k, rmse=pairs[u, v], direct_rmse=loss[k])
        )
    return summary


def fit_weighted(x, y, rows, omit=None):
    """The first two columns use a common power. The direct fit has its own power."""
    models = {}
    settings = [int(rows[0]["first"]), int(rows[0]["extra"]), int(rows[1]["count"])]
    for j, row in enumerate(rows):
        w = weights(x, y)[POWERS.index(row["power"])]
        fit = refit(x, y, settings, omit=omit, weights=w, grid=ALL)
        if j == 0:
            models.update({k: fit.models[k] for k in TARGETS[:2]})
        else:
            models["count"] = fit.models["count"]
    fit.models = models
    return fit


def experiment(task):
    outer, x, y, groups, rows, valid = task
    search = tune(x, y, groups)
    for option in search:
        option["outer"] = outer
    best = [min(search, key=lambda r: r[metric]) for metric in ("rmse", "direct_rmse")]
    fit = fit_weighted(x, y, best)
    if outer == -1:
        return search, best, fit
    p = fit.components(valid)
    return (
        search,
        best,
        pd.DataFrame(
            dict(
                row=rows,
                outer=outer,
                occurrence=p[:, 0],
                excess=p[:, 1],
                weighted=p[:, :2].sum(axis=1),
                direct=p[:, 2],
            )
        ),
    )


def train():
    start = time.monotonic()
    data = read_data()
    profiles, t, _, _ = partitions(data)
    x = data.iloc[t][FIELDS].reset_index(drop=True)
    y = data.C.to_numpy()[t].astype(float)
    groups = profiles[t]
    tasks = [
        (h, x.iloc[a], y[a], groups[a], t[b] + 1, x.iloc[b])
        for h, (_, _, a, b) in enumerate(blocks(groups))
    ]
    tasks.append((-1, x, y, groups, None, None))
    runs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(experiment, tasks)):
            print("Completed search", i + 1, flush=True)
            runs.append(result)
    summary = pd.DataFrame([row for grid, _, _ in runs for row in grid])
    original = pd.read_csv(OUT / "choices.csv").set_index("outer")
    check = summary[summary.power == 0].set_index("outer")
    np.testing.assert_allclose(check.rmse, original.rmse, rtol=1e-10)
    np.testing.assert_array_equal(check["first"], original.occurrence)
    np.testing.assert_array_equal(check.extra, original.excess)
    summary.to_csv(OUT / "weighted_search.csv", index=False)
    first = pd.read_csv(OUT / "outer.csv", float_precision="round_trip")
    first = first[["row", "outer", "repeat", "fold", "y", "prediction"]].rename(
        columns={"prediction": "original"}
    )
    outer = first.merge(
        pd.concat([p for _, _, p in runs[:-1]]), on=["row", "outer"], validate="1:1"
    )
    assert len(outer) == len(first)
    outer.to_csv(OUT / "weighted_outer.csv", index=False)
    metrics = {key: np.sqrt(np.mean((outer[key] - outer.y) ** 2)) for key in FAMILIES}
    choice = min(metrics, key=metrics.get)
    _, best, fit = runs[-1]
    joblib.dump(fit, OUT / "weighted.joblib")
    info = dict(
        procedure=choice,
        outer_rmse=metrics,
        selected=best,
        elapsed_seconds=round(time.monotonic() - start, 3),
        hashes={
            name: digest(ROOT / name)
            for name in [
                "VARIANCE.md",
                "results/weighted.joblib",
                "results/weighted_outer.csv",
                "results/weighted_search.csv",
            ]
        },
    )
    save_json(OUT / "weighted_fit.json", info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    train()
