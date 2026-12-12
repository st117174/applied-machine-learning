"""Evaluate locked component forecasts and compare identical cases from both studies."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from components import PLAN, indicators, matrix, terms
from data import CATEGORIES, FIELDS, OUT, ROOT, partitions, read_data
from train import digest

SYSTEMS = ["mean", "prior", "direct", "separate", "prediction"]


def archive(groups):
    file = ROOT / "data/flare.data1"
    if digest(file) != "5d278f5ba26a5ee00a19ce930d446e511c6772196e73f6ebc34d668fb4730819":
        raise ValueError("Unexpected 1969 archive")
    frame = pd.read_csv(
        file, header=None, skiprows=1, sep=r"\s+", names=FIELDS, usecols=range(10), dtype=str
    )
    for k, c in zip(FIELDS, CATEGORIES, strict=True):
        assert set(frame[k]) <= set(c)
    profiles = frame.agg("|".join, axis=1)
    keep = ~profiles.isin(groups)
    assert len(frame) == 323 and keep.sum() == 252 and profiles[keep].nunique() == 134
    pd.DataFrame(dict(row=frame.index + 1, profile=profiles, included=keep)).to_csv(
        OUT / "archive_split.csv", index=False
    )
    return frame.loc[keep]


def vectors(model, x):
    bits = indicators(x, model.encoder)
    columns = []
    for key in ["occurrence", "excess"]:
        part = model.models[key]
        columns.append(matrix(terms(bits, part.design), part.names, len(x))[:, 1:])
    return [row.tobytes() for row in np.column_stack(columns)]


def forecasts(info):
    model = joblib.load(OUT / "model.joblib")
    separate = joblib.load(OUT / "separate.joblib")
    data = read_data()
    profiles, t, s, f = partitions(data)
    assignments = np.full(len(data), "train", dtype=object)
    assignments[s] = "test"
    assignments[f] = "transfer"
    pd.DataFrame(dict(row=data.index + 1, profile=profiles, split=assignments)).to_csv(
        OUT / "splits.csv", index=False
    )
    inputs = {k: data.iloc[idx][FIELDS] for k, idx in [("train", t), ("test", s), ("transfer", f)]}
    inputs["archive"] = archive(profiles)
    seen = set(vectors(model, inputs["train"]))
    frames = []
    for split, x in inputs.items():
        p = model.components(x)
        novel = [v not in seen for v in vectors(model, x)]
        frames.append(
            pd.DataFrame(
                dict(
                    row=x.index + 1,
                    split=split,
                    repeat=0,
                    profile=x.agg("|".join, axis=1),
                    novel=novel,
                    mean=info["mean"],
                    occurrence=p[:, 0],
                    excess=p[:, 1],
                    direct=p[:, 2],
                    separate=separate.predict(x),
                    prediction=p[:, :2].sum(axis=1),
                    base_rate=info["occurrence"],
                )
            )
        )
    pd.concat(frames).to_csv(OUT / "outputs.csv", index=False)
    earlier = (
        pd.read_csv(ROOT / "data/flare.data1", header=None, skiprows=1, sep=r"\s+", usecols=[10])
        .iloc[:, 0]
        .to_numpy()
    )
    assert len(earlier) == 323 and np.issubdtype(earlier.dtype, np.integer) and min(earlier) >= 0
    for part in frames:
        y = earlier if part.split.iloc[0] == "archive" else data.C.to_numpy()
        part["y"] = y[part.row - 1]
    outer = pd.read_csv(OUT / "outer.csv", float_precision="round_trip")
    outer["split"] = "nested"
    outer["profile"] = profiles[outer.row - 1]
    # Estimate the baseline event rate without the corresponding outer block.
    events = (outer.y > 0).groupby(outer.outer).transform("sum")
    n = outer.groupby("outer").row.transform("size")
    outer["base_rate"] = (np.sum(data.C.to_numpy()[t] > 0) - events) / (len(t) - n)
    full = pd.concat([*frames, outer], ignore_index=True)
    file = ROOT / "reference/count_predictions.csv"
    assert digest(file) == "dbe0acaa253dcea0c35204044eefaed4c4b66be1beaffe7193afdc0463c42591"
    previous = pd.read_csv(file, float_precision="round_trip").rename(columns={"count": "prior"})
    keys = ["row", "split", "repeat", "profile", "y", "outer", "fold"]
    same = full.merge(
        previous[keys + ["prior", "mean"]], on=keys, validate="1:1", suffixes=("", "_check")
    )
    assert len(same) == len(full) == len(previous)
    np.testing.assert_allclose(same["mean"], same.mean_check, rtol=1e-13)
    same = same.drop(columns="mean_check")
    same.to_csv(OUT / "forecasts.csv", index=False)
    with np.load(OUT / "validation.npz") as fit:
        i, j, k = info["choices"]
        cv = fit["pred"]
        records = []
        np.testing.assert_array_equal(fit["row"], t + 1)
        for rep, p in enumerate(cv):
            records.append(
                pd.DataFrame(
                    dict(
                        row=t + 1,
                        profile=profiles[t],
                        repeat=rep,
                        y=data.C.to_numpy()[t],
                        occurrence=p[:, i, 0],
                        excess=p[:, j, 1],
                        prediction=p[:, i, 0] + p[:, j, 1],
                    )
                )
            )
    validation = pd.concat(records, ignore_index=True)
    validation.to_csv(OUT / "validation.csv", index=False)
    return same, validation


def scores(frame, key):
    y = frame.y.to_numpy()
    p = frame[key].to_numpy()
    error = p - y
    return dict(
        model=key,
        n=frame.row.nunique(),
        profiles=frame.profile.nunique(),
        mae=np.mean(abs(error)),
        rmse=np.sqrt(np.mean(error**2)),
        r2=1 - np.sum(error**2) / np.sum((y - y.mean()) ** 2),
        negative=np.mean(p < 0),
        bias=np.mean(error),
        mean_y=y.mean(),
        mean_p=p.mean(),
        mae_zero=np.mean(abs(error[y == 0])),
        mae_active=np.mean(abs(error[y > 0])),
        multiple_share=np.sum(error[y >= 2] ** 2) / np.sum(error**2),
    )


def parts(frame):
    event = (frame.y > 0).astype(float)
    a = frame.occurrence - event
    b = frame.excess - (frame.y - event)
    loss = np.mean((frame.prediction - frame.y) ** 2)
    first, extra, cross = np.mean(a * a), np.mean(b * b), 2 * np.mean(a * b)
    np.testing.assert_allclose(first + extra + cross, loss)
    return dict(
        n=frame.row.nunique(),
        rate=event.mean(),
        p=frame.occurrence.mean(),
        observed_excess=(frame.y - event).mean(),
        expected_excess=frame.excess.mean(),
        brier=first,
        baseline_brier=np.mean((frame.base_rate - event) ** 2),
        auc=roc_auc_score(event, frame.occurrence),
        extra_mse=extra,
        cross=cross,
        total=loss,
    )


def intervals(frame, rng, systems=SYSTEMS):
    losses = frame[systems].sub(frame.y, axis=0) ** 2
    table = losses.assign(n=1).groupby(frame.profile).sum().to_numpy()
    scores = []
    total = PLAN["paired_resamples"]
    for start in range(0, total, 250):
        draws = rng.integers(len(table), size=(min(250, total - start), len(table)))
        sums = table[draws].sum(axis=1)
        scores.append(np.sqrt(sums[:, :-1] / sums[:, [-1]]))
    sample = np.vstack(scores)
    original = np.sqrt(losses.mean(axis=0)).to_numpy()
    for j, key in enumerate(systems[:-1]):
        low, high = np.quantile(sample[:, -1] - sample[:, j], [0.025, 0.975])
        yield dict(reference=key, delta=original[-1] - original[j], low=low, high=high)


def diagnostic(frame):
    base = frame[(frame.split == "nested") & (frame.repeat == 0)].copy()
    base["residual"] = base.y - base.prediction
    base["zurich"] = base.profile.str[0]
    base["bin"] = pd.qcut(base.prediction, 5, labels=False, duplicates="drop") + 1
    base["event"] = base.y.gt(0).astype(float)
    for by in ("bin", "zurich"):
        base.groupby(by).agg(
            n=("row", "size"),
            prediction=("prediction", "mean"),
            observed=("y", "mean"),
            residual=("residual", "mean"),
            var_y=("y", "var"),
            var_e=("residual", "var"),
            event=("event", "mean"),
            probability=("occurrence", "mean"),
        ).to_csv(OUT / f"residual_{by}.csv")
    held = frame[frame.split.isin(["test", "transfer", "archive"])].copy()
    held["events"] = held.y.clip(upper=2).astype(int)
    records = []
    for (split, count), block in held.groupby(["split", "events"]):
        records.append(
            dict(
                split=split,
                events=count,
                n=len(block),
                observed=block.y.mean(),
                **{k: np.mean(abs(block[k] - block.y)) for k in SYSTEMS},
            )
        )
    pd.DataFrame(records).to_csv(OUT / "by_count.csv", index=False)


def evaluate():
    info = json.loads((OUT / "fit.json").read_text())
    for name, value in info["hashes"].items():
        if digest(ROOT / name) != value:
            raise ValueError(f"Run no longer matches {name}")
    full, cv = forecasts(info)
    diagnostic(full)
    errors = [dict(split="cv", **scores(cv, "prediction"))]
    component = []
    paired = []
    new = []
    rng = np.random.default_rng(PLAN["resampling_seed"] + 1)
    for split, block in full.groupby("split", sort=False):
        errors.extend(dict(split=split, **scores(block, key)) for key in SYSTEMS)
        component.append(dict(split=split, **parts(block)))
        if split != "train":
            paired.extend(dict(split=split, **row) for row in intervals(block, rng))
        if split in ("test", "transfer", "archive"):
            sample = block[block.novel.eq(True)]
            new.extend(dict(split=split, **scores(sample, key)) for key in SYSTEMS)
    repeated = [
        dict(repeat=rep, **scores(block, key))
        for rep, block in full[full.split == "nested"].groupby("repeat")
        for key in SYSTEMS
    ]
    for name, records in [
        ("metrics", errors),
        ("components", component),
        ("intervals", paired),
        ("novel", new),
        ("repeated", repeated),
    ]:
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    print(
        pd.DataFrame(errors)[["split", "model", "mae", "rmse", "r2", "bias"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()
