"""Paired omission of recorded activity indicators on the training profiles only."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from components import GRID, PLAN, indicators, refit
from data import FIELDS, OUT, partitions, read_data
from train import blocks, tune

# These codes turn every indicator involving an omitted field off in the
# configured six designs. They are never used as measurements.
MASKS = {
    "no_previous": {"previous": "1"},
    "no_dynamics": {"previous": "1", "activity": "1", "evolution": "2"},
}
MODELS = ["full", *MASKS]
MASKED_TERMS = {
    "previous": {"prior", "strong_prior"},
    "activity": {"steady"},
    "evolution": {"growth"},
}


def training_data():
    raw = read_data()
    profiles, train, _, _ = partitions(raw)
    x = raw.iloc[train][FIELDS].reset_index(drop=True)
    y = raw.C.to_numpy(dtype=float)[train]
    groups = profiles[train]
    assert len(x) == 796 and len(set(groups)) == 172
    return x, y, groups, train + 1


def fit_reduced(name):
    x, y, groups, rows = training_data()
    x = x.assign(**MASKS[name])
    logs = {"folds": [], "choices": [], "search": []}
    predictions, choices = [], []
    hidden = set().union(*(MASKED_TERMS[k] for k in MASKS[name]))
    for outer, (rep, fold, a, b) in enumerate(blocks(groups)):
        assert set(groups[a]).isdisjoint(groups[b])
        settings, _ = tune(x.iloc[a], y[a], groups[a], rows[a], outer, logs)
        model = refit(x.iloc[a], y[a], settings)
        bits = indicators(x, model.encoder)
        assert all(not bits[key].any() for key in hidden)
        assert all(
            hidden.isdisjoint(key.split("__"))
            for part in model.models.values()
            for key in part.names
        )
        choices.append((name, outer, *settings[:2], logs["choices"][-1][7]))
        predictions.append(
            pd.DataFrame(
                {
                    "row": rows[b],
                    "repeat": rep,
                    "fold": fold,
                    "outer": outer,
                    "y": y[b],
                    name: model.predict(x.iloc[b]),
                }
            )
        )
    return pd.concat(predictions, ignore_index=True), choices


def summarise(pred):
    x, y, profiles, rows = training_data()
    observed = pred.y.to_numpy()
    errors = pred[MODELS].to_numpy() - observed[:, None]
    projected = {
        model: x.drop(columns=list(MASKS.get(model, {})))
        .agg("|".join, axis=1)
        .to_numpy()
        for model in MODELS
    }
    matches = dict.fromkeys(MODELS, 0)
    for outer, (rep, fold, a, b) in enumerate(blocks(profiles)):
        part = pred.loc[pred.outer.eq(outer)]
        assert part.repeat.eq(rep).all() and part.fold.eq(fold).all()
        np.testing.assert_array_equal(part.row, rows[b])
        np.testing.assert_array_equal(part.y, y[b])
        for model, keys in projected.items():
            matches[model] += np.isin(keys[b], keys[a]).sum()
    assert matches["full"] == 0 and len(observed) == len(rows) * len(PLAN["seeds"])
    group = pd.Series(profiles, index=rows).loc[pred.row].to_numpy()
    totals = pd.DataFrame(errors**2).groupby(group).sum()
    sizes = pd.Series(group).value_counts().loc[totals.index].to_numpy()
    rng = np.random.default_rng(117174)
    weights = rng.multinomial(
        len(sizes), np.full(len(sizes), 1 / len(sizes)), size=5000
    )
    draws = np.sqrt((weights @ totals.to_numpy()) / (weights @ sizes)[:, None])
    low, high = np.quantile(draws[:, [0]] - draws, [0.025, 0.975], axis=0)
    rmse = np.sqrt((errors**2).mean(axis=0))
    return pd.DataFrame(
        {
            "model": MODELS,
            "rmse": rmse,
            "mae": np.abs(errors).mean(axis=0),
            "r2": 1 - rmse**2 / observed.var(),
            "delta_rmse": rmse[0] - rmse,
            "low": low,
            "high": high,
            "predictions": len(observed),
            "matching_reduced_profiles": [matches[k] for k in MODELS],
        }
    )


def run():
    base = pd.read_csv(OUT / "outer.csv").rename(columns={"prediction": "full"})
    keys = ["row", "repeat", "fold", "outer", "y"]
    pred = base[keys + ["full"]]
    settings = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for reduced, choices in pool.map(fit_reduced, MASKS):
            pred = pred.merge(reduced, on=keys, validate="one_to_one")
            settings.extend(choices)
    choices = pd.DataFrame(
        settings, columns=["model", "outer", "occurrence", "excess", "inner_rmse"]
    )
    choices.to_csv(OUT / "history_choices.csv", index=False)
    pred.to_csv(OUT / "history_predictions.csv", index=False)
    metrics = summarise(pred)
    metrics.to_csv(OUT / "history_metrics.csv", index=False)
    print(metrics.to_string(index=False))


def check():
    pred = pd.read_csv(OUT / "history_predictions.csv")
    settings = pd.read_csv(OUT / "history_choices.csv")
    base = pd.read_csv(OUT / "outer.csv")
    np.testing.assert_allclose(pred.full, base.prediction, rtol=0, atol=1e-12)
    verify = summarise(pred)
    pd.testing.assert_frame_equal(
        verify, pd.read_csv(OUT / "history_metrics.csv"), atol=1e-12, rtol=1e-12
    )
    x, y, groups, _ = training_data()
    selected = settings.set_index(["model", "outer"])
    assert selected.index.is_unique and len(settings) == len(MASKS) * 15
    for name, mask in MASKS.items():
        reduced = x.assign(**mask)
        for outer, (_, _, a, b) in enumerate(blocks(groups)):
            row = selected.loc[(name, outer)]
            idx = [int(row.occurrence), int(row.excess), 0]
            assert all(0 <= j < len(GRID) for j in idx)
            model = refit(reduced.iloc[a], y[a], idx)
            forecast = model.predict(reduced.iloc[b])
            np.testing.assert_allclose(
                forecast, pred.loc[pred.outer.eq(outer), name], atol=1e-12, rtol=0
            )
    print("Verified 30 reduced fits, 15 paired outer blocks and all history estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    check() if args.check else run()
