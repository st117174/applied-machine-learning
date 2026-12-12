"""Evaluate the frozen forecast, including the independent earlier archive."""

import json
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from count_model import CFG
from data import CATEGORIES, FIELDS, OUT, ROOT, partitions, read_data
from experiment import metrics
from train_counts import file_hash

SYSTEMS = ["mean", "previous", "count"]


def archive_input(seen):
    src = ROOT / "data/flare.data1"
    if file_hash(src) != CFG["external_sha256"]:
        raise ValueError("Unexpected checksum for 1969 data")
    inputs = pd.read_csv(
        src,
        sep=r"\s+",
        skiprows=1,
        header=None,
        usecols=range(10),
        names=FIELDS,
        dtype=str,
    )
    assert inputs.shape == (323, 10) and not inputs.isna().any().any()
    for col, levels in zip(FIELDS, CATEGORIES):
        assert set(inputs[col]) <= set(levels)
    profiles = inputs.agg("|".join, axis=1)
    keep = ~profiles.isin(seen)
    assert keep.sum() == 252 and profiles[keep].nunique() == 134
    manifest = pd.DataFrame(dict(row=inputs.index + 1, profile=profiles, included=keep))
    return inputs[keep], manifest


def paired_interval(frame, rng):
    """Resample whole profiles, including all predictions for a row."""
    local = pd.DataFrame({"n": 1, "profile": frame.profile})
    for key in SYSTEMS:
        local[key] = (frame[key] - frame.y) ** 2
    table = local.groupby("profile").sum()[["n", *SYSTEMS]].to_numpy()
    samples = []
    left = CFG["paired_bootstrap"]
    while left:
        k = min(left, 250)
        batch = table[rng.integers(len(table), size=(k, len(table)))].sum(1)
        samples.append(np.sqrt(batch[:, 1:] / batch[:, 0:1]))
        left -= k
    scores = np.concatenate(samples)
    original = np.sqrt(table[:, 1:].sum(0) / len(frame))
    for j in (0, 1):
        diff = scores[:, 2] - scores[:, j]
        lo, hi = np.quantile(diff, [0.025, 0.975])
        yield dict(
            reference=SYSTEMS[j], delta=original[2] - original[j], low=lo, high=hi
        )


def summarize(frame, split, label):
    y = frame.y.to_numpy()
    p = frame[label].to_numpy()
    e = p - y
    return dict(
        split=split,
        model=label,
        n=frame.row.nunique(),
        profiles=frame.profile.nunique(),
        **metrics(y, p),
        auc=roc_auc_score(y > 0, p),
        mean_y=y.mean(),
        mean_p=p.mean(),
        mae_zero=np.mean(abs(e[y == 0])),
        mae_active=np.mean(abs(e[y > 0])),
        active=frame.loc[y > 0, "row"].nunique(),
        multiple=frame.loc[y >= 2, "row"].nunique(),
        multiple_fraction=np.sum(e[y >= 2] ** 2) / np.sum(e**2),
    )


def support_checks(model, data, train, other, full):
    """Describe overlap after coding without changing the registered test sets."""
    rows = []
    for split in ("test", "transfer", "archive"):
        frame = full[full.split == split]
        x = other if split == "archive" else data.iloc[frame.row - 1][FIELDS]
        assert np.array_equal(x.index + 1, frame.row)
        references = {"train": data.iloc[train][FIELDS]}
        if split == "archive":
            references["1978"] = data[FIELDS]
        for ref, known in references.items():
            designs = {
                "codes": (known.values, x.values),
                "varying": (known[FIELDS[:-1]].values, x[FIELDS[:-1]].values),
                "model": (
                    model["features"].transform(known),
                    model["features"].transform(x),
                ),
            }
            for basis, (base, new) in designs.items():
                vectors = pd.Series(list(map(tuple, new)))
                unseen = ~vectors.isin(set(map(tuple, base)))
                sample = frame.loc[unseen.to_numpy()]
                row = dict(
                    split=split,
                    reference=ref,
                    basis=basis,
                    total=len(x),
                    distinct=vectors.nunique(),
                    novel_rows=len(sample),
                    novel_vectors=vectors[unseen].nunique(),
                )
                for key in SYSTEMS:
                    row["rmse_" + key] = np.mean((sample[key] - sample.y) ** 2) ** 0.5
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "count_support.csv", index=False)


def score():
    choice = json.loads((OUT / "count_selection.json").read_text())
    for item, path in [
        ("model", OUT / "count.joblib"),
        ("config", ROOT / "config/counts.json"),
        ("protocol", ROOT / "PROTOCOL.md"),
    ]:
        assert file_hash(path) == choice[item + "_sha256"]
    model = joblib.load(OUT / "count.joblib")
    previous = joblib.load(OUT / "refined.joblib")
    data = read_data()
    g, train, test, transfer = partitions(data)
    other, manifest = archive_input(g)
    manifest.to_csv(OUT / "archive_split.csv", index=False)
    frames = []
    for split, features in [
        ("train", data.iloc[train][FIELDS]),
        ("test", data.iloc[test][FIELDS]),
        ("transfer", data.iloc[transfer][FIELDS]),
        ("archive", other),
    ]:
        sheet = pd.DataFrame(
            dict(
                row=features.index + 1,
                split=split,
                repeat=0,
                profile=features.agg("|".join, axis=1),
                mean=choice["train_mean"],
                previous=previous.predict(features),
                count=model.predict(features),
            )
        )
        if split == "transfer":
            unshared = deepcopy(model)
            unshared["features"]["morphology"].share_extent = False
            sheet["no_extent"] = unshared.predict(features)
        frames.append(sheet)
    # The archive's target column is read only after all predictions are saved.
    blind = pd.concat(frames, ignore_index=True)
    blind.to_csv(OUT / "count_outputs.csv", index=False)
    archive_y = (
        pd.read_csv(
            ROOT / "data/flare.data1", sep=r"\s+", skiprows=1, header=None, usecols=[10]
        )
        .iloc[:, 0]
        .to_numpy()
    )
    assert (
        len(archive_y) == 323
        and (archive_y >= 0).all()
        and np.issubdtype(archive_y.dtype, np.integer)
    )
    for frame in frames:
        y = archive_y if frame.split.iloc[0] == "archive" else data.C.to_numpy()
        frame["y"] = y[frame.row - 1]
    nested = pd.read_csv(OUT / "count_outer.csv", float_precision="round_trip")
    nested["profile"] = g[nested.row - 1]
    nested["split"] = "nested"
    full = pd.concat([*frames, nested], ignore_index=True)
    full.to_csv(OUT / "count_predictions.csv", index=False)
    cv = pd.read_csv(OUT / "count_cv.csv", float_precision="round_trip")
    cv_rows = pd.concat(
        [
            pd.DataFrame(
                dict(
                    row=cv.row,
                    profile=g[cv.row - 1],
                    y=data.C.to_numpy()[cv.row - 1],
                    count=cv[f"cv_{j}"],
                )
            )
            for j in range(len(CFG["cv_seeds"]))
        ],
        ignore_index=True,
    )
    scores = [summarize(cv_rows, "cv", "count")]
    intervals = []
    rng = np.random.default_rng(CFG["seed"] + 1)
    for split, frame in full.groupby("split", sort=False):
        for label in SYSTEMS:
            scores.append(summarize(frame, split, label))
        if split == "transfer":
            scores.append(summarize(frame, split, "no_extent"))
        if split != "train":
            intervals.extend(
                dict(split=split, **r) for r in paired_interval(frame, rng)
            )
    pd.DataFrame(intervals).to_csv(OUT / "count_intervals.csv", index=False)
    rows = []
    for rep, part in nested.groupby("repeat"):
        for label in SYSTEMS:
            rows.append(dict(repeat=rep, **summarize(part, "nested", label)))
    pd.DataFrame(rows).to_csv(OUT / "count_repeats.csv", index=False)
    # Use one outer prediction per observation to study residuals by estimated level.
    oof = nested[nested.repeat == 0].copy()
    oof["residual"] = oof.y - oof["count"]
    oof["class"] = data.zurich.to_numpy()[oof.row - 1]
    oof["bin"] = pd.qcut(oof["count"], 5, labels=False, duplicates="drop") + 1
    for key in ("class", "bin"):
        diag = oof.groupby(key).agg(
            n=("row", "size"),
            mean_p=("count", "mean"),
            mean_y=("y", "mean"),
            variance=("y", "var"),
            mean_residual=("residual", "mean"),
            resid_var=("residual", "var"),
        )
        diag.to_csv(OUT / f"count_{key}.csv")
    support_checks(model, data, train, other, full)
    report = pd.DataFrame(scores)
    report.to_csv(OUT / "count_metrics.csv", index=False)
    print(
        report[["split", "model", "n", "mae", "rmse", "r2", "bias", "auc"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    score()
