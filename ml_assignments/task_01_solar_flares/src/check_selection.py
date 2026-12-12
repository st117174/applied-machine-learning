"""Verify grouped nested selection using only the 1978 training rows."""

import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from components import PLAN, refit
from data import FIELDS, OUT, ROOT

GRID = list(product(PLAN["designs"], PLAN["penalties"]))
TARGETS = ["occurrence", "excess", "count"]


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11, equal_nan=False)


def training_rows():
    # Only the row identifiers of the original training partition are needed.
    ids = pd.read_csv(OUT / "splits.csv", usecols=["row", "split"])
    rows = ids.loc[ids.split == "train", "row"].to_numpy()
    keep = set(rows)
    data = pd.read_csv(
        ROOT / "data/flare.data2",
        sep=r"\s+",
        skiprows=lambda line: line not in keep,
        header=None,
        names=FIELDS + ["C"],
        usecols=range(11),
        dtype=str,
    )
    profiles = data[FIELDS].agg("|".join, axis=1).to_numpy()
    assert len(rows) == len(data) == 796 and len(set(profiles)) == 172
    assert np.all(np.diff(rows) > 0) and "F" not in set(data.zurich)
    return rows, data[FIELDS], data.C.to_numpy(float), profiles


def splits(indices, profiles):
    for rep, seed in enumerate(PLAN["seeds"]):
        cv = GroupKFold(PLAN["folds"], shuffle=seed is not None, random_state=seed)
        for fold, (a, b) in enumerate(cv.split(indices, groups=profiles[indices])):
            train, valid = indices[a], indices[b]
            assert set(profiles[train]).isdisjoint(profiles[valid])
            yield rep, fold, train, valid


def settings(choice, scores):
    assert list(zip(scores.design, scores.penalty)) == GRID
    assert np.array_equal(scores.id, np.arange(len(GRID)))
    joint = [int(choice[k]) for k in ("occurrence", "excess", "direct")]
    separate = [int(choice[k]) for k in ("separate_first", "separate_extra", "direct")]
    assert min(joint) >= 0 and max(joint) < len(GRID)
    np.testing.assert_array_equal(separate, scores[TARGETS].to_numpy().argmin(axis=0))
    close(choice.direct_rmse, scores["count"].min())
    assert choice.rmse <= choice.separate_rmse + 1e-12
    return joint, separate


def check_grid(rows, y, scores, choice, joint, separate):
    with np.load(OUT / "validation.npz") as archive:
        np.testing.assert_array_equal(archive["row"], rows)
        pred = archive["pred"]
    assert pred.shape == (3, len(y), 48, 3) and np.isfinite(pred).all()
    assert pred.min() >= 0 and pred[..., 0].max() <= 1 + 1e-9
    targets = np.column_stack((y > 0, np.maximum(y - 1, 0), y))
    close(scores[TARGETS], np.sqrt(((pred - targets[None, :, None, :]) ** 2).mean((0, 1))))
    # Sum the forecasts before squaring, independently of the matrix expansion.
    pairs = np.empty((len(GRID), len(GRID)))
    for i, j in np.ndindex(pairs.shape):
        error = pred[:, :, i, 0] + pred[:, :, j, 1] - y
        pairs[i, j] = np.sqrt(np.mean(error**2))
    saved = pd.read_csv(OUT / "pair_rmse.csv", index_col="occurrence")
    np.testing.assert_array_equal(saved.index, np.arange(len(GRID)))
    np.testing.assert_array_equal(saved.columns.astype(int), np.arange(len(GRID)))
    close(saved, pairs)
    np.testing.assert_array_equal(joint[:2], np.unravel_index(pairs.argmin(), pairs.shape))
    close([choice.rmse, choice.separate_rmse], [pairs.min(), pairs[tuple(separate[:2])]])
    validation = pd.read_csv(OUT / "validation.csv")
    np.testing.assert_array_equal(validation.row, np.tile(rows, len(pred)))
    np.testing.assert_array_equal(validation["repeat"], np.repeat(np.arange(len(pred)), len(y)))
    close(validation.y, np.tile(y, len(pred)))
    first = pred[:, :, joint[0], 0].ravel()
    extra = pred[:, :, joint[1], 1].ravel()
    close(
        validation[["occurrence", "excess", "prediction"]],
        np.column_stack((first, extra, first + extra)),
    )
    return pred


def check_weights(x, y, joint, separate):
    record = json.loads((OUT / "fit.json").read_text())
    assert record["choices"] == joint and record["separate"] == separate
    assert record["setting"] == [list(GRID[j]) for j in joint]
    close([record["mean"], record["occurrence"]], [y.mean(), (y > 0).mean()])
    weights = pd.read_csv(OUT / "coefficients.csv")
    for name, ids in [("model", joint), ("separate", separate)]:
        saved = joblib.load(OUT / f"{name}.joblib")
        fresh = refit(x, y, ids)
        parts = fresh.components(x)
        if name == "model":
            training_parts = parts
        close(saved.components(x), parts)
        close(saved.predict(x), parts[:, 0] + parts[:, 1])
        for key in TARGETS:
            a, b = saved.models[key], fresh.models[key]
            assert (a.design, a.penalty, a.names) == (b.design, b.penalty, b.names)
            close(a.coef, b.coef)
            close(a.scale, b.scale)
            assert a.coef.min() >= 0 and (key != "occurrence" or a.coef.sum() <= 1 + 1e-9)
            if name == "model" and key != "count":
                table = weights[weights.component == key]
                assert table.feature.tolist() == ["intercept", *a.names]
                close(table.raw, a.coef)
                close(table.scale, a.scale)
                close(table.standard, a.coef * a.scale)
    return training_parts


def check_components(y, fitted, outer):
    """Reconstruct training and nested errors, including their cross term."""
    path = OUT / "components.csv"
    labels = pd.read_csv(path, usecols=["split"])
    skip = labels.index[~labels.split.isin(["train", "nested"])] + 1
    table = pd.read_csv(path, skiprows=skip).set_index("split")
    for label in ("train", "nested"):
        if label == "train":
            truth, p, q = y, fitted[:, 0], fitted[:, 1]
            baseline = (y > 0).mean()
        else:
            truth = outer.y.to_numpy()
            p, q = outer.occurrence.to_numpy(), outer.excess.to_numpy()
            held = (outer.y > 0).groupby(outer.outer)
            baseline = ((y > 0).sum() - held.transform("sum")) / (len(y) - held.transform("size"))
        active = truth > 0
        extra = np.maximum(truth - 1, 0)
        a, b = p - active, q - extra
        n = active.sum()
        ranks = pd.Series(p).rank().to_numpy()
        auc = (ranks[active].sum() - n * (n + 1) / 2) / (n * (len(p) - n))
        expected = dict(
            n=len(y),
            rate=active.mean(),
            p=p.mean(),
            observed_excess=extra.mean(),
            expected_excess=q.mean(),
            brier=np.mean(a**2),
            baseline_brier=np.mean((baseline - active) ** 2),
            auc=auc,
            extra_mse=np.mean(b**2),
            cross=2 * np.mean(a * b),
            total=np.mean((p + q - truth) ** 2),
        )
        close(table.loc[label, list(expected)], list(expected.values()))


def check():
    rows, x, y, profiles = training_rows()
    all_rows = np.arange(len(rows))
    choices = pd.read_csv(OUT / "choices.csv", index_col="outer")
    search = pd.read_csv(OUT / "search.csv")
    outer = pd.read_csv(OUT / "outer.csv", float_precision="round_trip")
    blocks = list(splits(all_rows, profiles))
    np.testing.assert_array_equal(choices.index.sort_values(), np.arange(-1, len(blocks)))
    assert len(search) == len(choices) * len(GRID) and len(outer) == len(rows) * 3
    assert np.isfinite(search[TARGETS]).all().all()
    ledger = []
    for k, (rep, fold, a, b) in enumerate(blocks + [(None, None, all_rows, None)]):
        run = k if b is not None else -1
        choice = choices.loc[run]
        assert choice.n == len(a)
        scores = search[search.outer == run].sort_values("id")
        joint, separate = settings(choice, scores)
        if run == -1:
            pred = check_grid(rows, y, scores, choice, joint, separate)
            fitted = check_weights(x, y, joint, separate)
            check_components(y, fitted, outer)
        else:
            saved = outer[outer.outer == run]
            np.testing.assert_array_equal(saved.row, rows[b])
            assert (saved["repeat"] == rep).all() and (saved.fold == fold).all()
            close(saved.y, y[b])
            close(saved["mean"], y[a].mean())
            parts = refit(x.iloc[a], y[a], joint).components(x.iloc[b])
            close(saved[["occurrence", "excess", "direct"]], parts)
            close(saved.prediction, parts[:, 0] + parts[:, 1])
            close(saved.separate, refit(x.iloc[a], y[a], separate).predict(x.iloc[b]))
        for r, f, u, v in splits(a, profiles):
            ledger.extend((run, r, f, row) for row in rows[v])
            if run == -1:
                # Check the selected tensor columns on their own training folds.
                for ids in (joint, separate):
                    fit = refit(x.iloc[u], y[u], ids)
                    close(pred[r, v][:, ids, range(3)], fit.components(x.iloc[v]))
    folds = pd.read_csv(OUT / "folds.csv")
    np.testing.assert_array_equal(folds[["outer", "repeat", "fold", "row"]], ledger)
    print(
        f"Verified {len(ledger)} fold assignments, {len(outer)} predictions, "
        f"{len(GRID) ** 2} pairs and both fitted models."
    )


if __name__ == "__main__":
    check()
