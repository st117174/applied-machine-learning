"""Reproduce the held-out evaluations from source rows and frozen estimators."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (brier_score_loss, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score, root_mean_squared_error)

from components import indicators, terms
from data import C, FIELDS, OUT, ROOT, read_data

MODELS = ["mean", "prior", "direct", "separate", "prediction"]
equal = np.testing.assert_array_equal


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=False)


def read(name):
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def samples():
    current = read_data()
    earlier = pd.read_csv(ROOT / "data/flare.data1", sep=r"\s+", skiprows=1, header=None,
                          names=FIELDS + ["C", "M", "X"], dtype=str)
    for data, name in [(current, "splits"), (earlier, "archive_split")]:
        data.index += 1
        data["profile"] = ["|".join(row) for row in data[FIELDS].to_numpy()]
        manifest = read(name)
        equal(manifest.row, data.index)
        equal(manifest.profile, data.profile)
    pool = np.unique(current.profile[current.zurich != "F"])
    size = int(np.ceil(len(pool) * C["test_group_fraction"]))
    held = np.random.RandomState(C["seed"]).permutation(pool)[:size]
    split = np.select([current.zurich == "F", current.profile.isin(held)],
                      ["transfer", "test"], default="train")
    equal(read("splits").split, split)
    # Match the raw ten-field tuples before any model-specific encoding.
    known = pd.MultiIndex.from_frame(current[FIELDS])
    overlap = pd.MultiIndex.from_frame(earlier[FIELDS]).isin(known)
    equal(read("archive_split").included, ~overlap)
    assert overlap.sum() == 71 and earlier.profile[overlap].nunique() == 23
    result = {k: current[split == k] for k in ("train", "test", "transfer")}
    result["archive"] = earlier[~overlap]
    equal([len(d) for d in result.values()], [796, 227, 43, 252])
    equal([d.profile.nunique() for d in result.values()], [172, 44, 28, 134])
    return result


def check_metrics(name, blocks, models, index="split"):
    table = read(name).set_index([index, "model"])
    checked = 0
    for split, frame in blocks.items():
        y = frame.y
        for key in (["prediction"] if split == "cv" else models):
            p = frame[key]
            squared = (y - p)**2
            expected = [frame.row.nunique(), frame.profile.nunique(), mean_absolute_error(y, p),
                        root_mean_squared_error(y, p), r2_score(y, p), (p < 0).mean(),
                        p.mean() - y.mean(), y.mean(), p.mean(), (y - p).abs()[y == 0].mean(),
                        (y - p).abs()[y > 0].mean(), squared[y >= 2].sum() / squared.sum()]
            close(table.loc[(split, key)], expected)
            checked += 1
    assert checked == len(table)


def check():
    data = samples()
    models = ("model", "separate", "weighted")
    model, separate, weighted = [joblib.load(OUT / f"{k}.joblib") for k in models]
    full, comparison = read("forecasts"), read("comparison_predictions")
    keys = ["split", "repeat", "row", "profile", "y"]
    equal(full[keys].to_numpy(), comparison[keys].to_numpy())
    old = pd.read_csv(ROOT / "reference/count_predictions.csv", float_precision="round_trip")
    close(full.prior, old.set_index(keys)["count"].reindex(pd.MultiIndex.from_frame(full[keys])))
    close(comparison[["original", "mean", "prior"]], full[["prediction", "mean", "prior"]])
    choice = json.loads((OUT / "weighted_fit.json").read_text())["procedure"]
    close(comparison.selected, comparison[choice])
    output = read("outputs")
    pd.testing.assert_frame_equal(output, full.loc[full.split != "nested", output.columns],
                                  check_dtype=False, check_exact=True)
    frames, alternatives = (dict(iter(d.groupby("split"))) for d in (full, comparison))
    train_y = data["train"].C
    for split, x in data.items():
        f, other = frames[split], alternatives[split]
        equal(f.row, x.index)
        equal(f.profile, x.profile)
        equal(f.y, x.C.astype(int))
        close(f["mean"], train_y.mean())
        close(f.base_rate, (train_y > 0).mean())
        close(f[["occurrence", "excess", "direct"]], model.components(x))
        close(f.separate, separate.predict(x))
        close(other.weighted, weighted.predict(x))
        close(other.direct, weighted.components(x)[:, 2])
        bits = indicators(x, model.encoder)
        columns = []
        for fit in (model.models["occurrence"], model.models["excess"]):
            values = terms(bits, fit.design)
            columns.extend(values[k] for k in fit.names)
        vectors = pd.MultiIndex.from_arrays(columns)
        if split == "train":
            seen = vectors
        equal(f.novel, ~vectors.isin(seen))
    for saved, name in [(frames["nested"], "outer"), (alternatives["nested"], "weighted_outer")]:
        block = read(name)
        common = block.columns.intersection(saved.columns)
        close(saved[common], block[common])
    close(full.prediction, full.occurrence + full.excess)
    components = read("components").set_index("split")
    for split, f in frames.items():
        active = f.y > 0
        extra = (f.y - 1).clip(lower=0)
        first = brier_score_loss(active, f.occurrence)
        second = mean_squared_error(extra, f.excess)
        total = mean_squared_error(f.y, f.prediction)
        close(components.loc[split], [f.row.nunique(), active.mean(), f.occurrence.mean(),
              extra.mean(), f.excess.mean(), first, brier_score_loss(active, f.base_rate),
              roc_auc_score(active, f.occurrence), second, total - first - second, total])
    check_metrics("metrics", dict(frames, cv=read("validation")), MODELS)
    check_metrics("comparison", alternatives, ["mean", "prior", "original", "weighted", "direct"])
    check_metrics("novel", dict(iter(full[full.novel.eq(True)].groupby("split"))), MODELS)
    check_metrics("repeated", dict(iter(frames["nested"].groupby("repeat"))), MODELS, "repeat")
    print("Verified both archives, fixed forecasts, component errors and summary metrics.")


if __name__ == "__main__":
    check()
