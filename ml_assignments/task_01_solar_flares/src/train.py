"""Nested selection of the additive count forecast using only training profiles."""

import platform
import time
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from components import GRID, PLAN, TARGETS, candidates, refit, responses
from data import FIELDS, OUT, ROOT, partitions, read_data, save_json


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def blocks(groups):
    for repeat, seed in enumerate(PLAN["seeds"]):
        cv = GroupKFold(PLAN["folds"], shuffle=seed is not None, random_state=seed)
        for fold, (a, b) in enumerate(cv.split(groups, groups=groups)):
            yield repeat, fold, a, b


def choose(y, pred):
    """Minimise pooled squared error, including the cross term between components."""
    y = np.tile(y, len(pred))
    scores = pred.reshape(len(y), len(GRID), 3)
    losses = np.mean((scores - responses(y)[:, None, :]) ** 2, axis=0)
    first, extra = scores[:, :, 0], scores[:, :, 1]
    error = first - y[:, None]
    pairs = (
        (error**2).mean(axis=0)[:, None] + (extra**2).mean(axis=0) + 2 * (error.T @ extra) / len(y)
    )
    i, j = np.unravel_index(pairs.argmin(), pairs.shape)
    separate = losses.argmin(axis=0)
    return (
        [int(i), int(j), int(separate[2])],
        separate,
        np.sqrt(losses),
        np.sqrt(np.maximum(pairs, 0)),
    )


def tune(x, y, groups, rows, outer, logs):
    results = np.full((len(PLAN["seeds"]), len(x), len(GRID), 3), np.nan)
    for rep, k, a, b in blocks(groups):
        assert set(groups[a]).isdisjoint(groups[b])
        results[rep, b] = candidates(x.iloc[a], y[a], x.iloc[b])
        logs["folds"].extend((outer, rep, k, int(idx)) for idx in rows[b])
    assert np.isfinite(results).all()
    chosen, separate, metrics, joint = choose(y, results)
    for i, (basis, penalty) in enumerate(GRID):
        logs["search"].append((outer, i, basis, penalty, *metrics[i]))
    logs["choices"].append(
        (
            outer,
            len(x),
            *chosen,
            *separate[:2],
            joint[tuple(chosen[:2])],
            joint[tuple(separate[:2])],
            metrics[chosen[2], 2],
        )
    )
    if outer == -1:
        pd.DataFrame(joint).rename_axis("occurrence").to_csv(OUT / "pair_rmse.csv")
        np.savez_compressed(OUT / "validation.npz", row=rows, pred=results)
    return chosen, separate


def bootstrap(model, x, y, groups, settings):
    """Resample all rows of a profile and track absent columns explicitly."""
    from components import indicators, matrix, terms

    features = {}
    omitted = {}
    estimates = []
    bits = indicators(x, model.encoder)
    for key in TARGETS[:2]:
        fit = model.models[key]
        for j, name in enumerate(["intercept", *fit.names]):
            estimates.append((key, name, fit.coef[j], fit.coef[j] * fit.scale[j], fit.scale[j]))
        j = int(np.argmax((fit.coef * fit.scale)[1:]))
        values = matrix(terms(bits, fit.design), fit.names, len(x))[:, 1:]
        corr = np.corrcoef(values.T)[j]
        peer = int(np.argmax(np.where(np.arange(len(corr)) == j, -1, np.abs(corr))))
        omitted[key] = fit.names[peer]
        features[key] = (fit.names[j], float(corr[peer]))
    pd.DataFrame(estimates, columns=["component", "feature", "raw", "standard", "scale"]).to_csv(
        OUT / "coefficients.csv", index=False
    )
    reduced = refit(x, y, settings, omitted)
    rng = np.random.default_rng(PLAN["resampling_seed"])
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    samples = []
    for draw in range(PLAN["model_resamples"]):
        a = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        fit = refit(x.iloc[a], y[a], settings)
        for key, (feature, _) in features.items():
            reg = fit.models[key]
            beta = dict(zip(reg.names, reg.coef[1:])).get(feature, np.nan)
            samples.append((draw, key, feature, beta))
    table = pd.DataFrame(samples, columns=["draw", "component", "feature", "raw"])
    table.to_csv(OUT / "bootstrap.csv", index=False)
    summary = []
    for key, (feature, correlation) in features.items():
        fit = model.models[key]
        j = fit.names.index(feature) + 1
        series = table.loc[table.component == key, "raw"].dropna()
        other = reduced.models[key]
        value = dict(zip(other.names, other.coef[1:]))[feature]
        summary.append(
            (
                key,
                feature,
                fit.coef[j],
                fit.coef[j] * fit.scale[j],
                len(series),
                np.mean(series > 1e-8),
                *series.quantile([0.025, 0.975]),
                omitted[key],
                correlation,
                value,
            )
        )
    pd.DataFrame(
        summary,
        columns=[
            "component",
            "feature",
            "raw",
            "standard",
            "available",
            "positive",
            "low",
            "high",
            "peer",
            "r",
            "without_peer",
        ],
    ).to_csv(OUT / "stability.csv", index=False)


def train():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    data = read_data()
    profiles, train_rows, _, _ = partitions(data)
    x = data.iloc[train_rows][FIELDS].reset_index(drop=True)
    y = data.C.to_numpy()[train_rows].astype(float)
    groups = profiles[train_rows]
    rows = train_rows + 1
    logs = {"folds": [], "choices": [], "search": []}
    forecasts = []
    for outer, (rep, k, a, b) in enumerate(blocks(groups)):
        choices, separate = tune(x.iloc[a], y[a], groups[a], rows[a], outer, logs)
        fitted = refit(x.iloc[a], y[a], choices)
        parts = fitted.components(x.iloc[b])
        independent = refit(x.iloc[a], y[a], separate).predict(x.iloc[b])
        forecasts.append(
            pd.DataFrame(
                dict(
                    row=rows[b],
                    repeat=rep,
                    fold=k,
                    outer=outer,
                    y=y[b],
                    mean=y[a].mean(),
                    occurrence=parts[:, 0],
                    excess=parts[:, 1],
                    direct=parts[:, 2],
                    separate=independent,
                    prediction=parts[:, :2].sum(axis=1),
                )
            )
        )
        print(f"Outer {outer + 1:02}: {GRID[choices[0]]} + {GRID[choices[1]]}", flush=True)
    pd.concat(forecasts).to_csv(OUT / "outer.csv", index=False)
    chosen, independent = tune(x, y, groups, rows, -1, logs)
    columns = {
        "folds": ["outer", "repeat", "fold", "row"],
        "search": ["outer", "id", "design", "penalty", "occurrence", "excess", "count"],
        "choices": [
            "outer",
            "n",
            "occurrence",
            "excess",
            "direct",
            "separate_first",
            "separate_extra",
            "rmse",
            "separate_rmse",
            "direct_rmse",
        ],
    }
    for key, values in logs.items():
        pd.DataFrame(values, columns=columns[key]).to_csv(OUT / (key + ".csv"), index=False)
    model = refit(x, y, chosen)
    joblib.dump(model, OUT / "model.joblib")
    joblib.dump(refit(x, y, independent), OUT / "separate.joblib")
    bootstrap(model, x, y, groups, chosen)
    files = [
        "config/components.json",
        "config/experiment.json",
        "PROTOCOL.md",
        "results/model.joblib",
        "results/separate.joblib",
        "results/outer.csv",
        "results/validation.npz",
    ]
    record = dict(
        choices=chosen,
        setting=[GRID[j] for j in chosen],
        separate=independent.tolist(),
        mean=y.mean(),
        occurrence=np.mean(y > 0),
        rows=len(y),
        profiles=len(set(groups)),
        hashes={f: digest(ROOT / f) for f in files},
        seconds=round(time.monotonic() - start, 3),
        python=platform.python_version(),
        platform=platform.system(),
        machine=platform.machine(),
    )
    save_json(OUT / "fit.json", record)
    print(record["setting"], record["seconds"], flush=True)


if __name__ == "__main__":
    train()
