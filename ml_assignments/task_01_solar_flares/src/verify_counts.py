"""Audit the archived predictions and uncertainty estimates without fitting models."""

import json
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from count_model import CFG
from data import CATEGORIES, FIELDS, OUT, ROOT, partitions, read_data

MODELS = ["mean", "previous", "count"]


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def close(observed, expected):
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-12)


def archive(seen):
    path = ROOT / "data/flare.data1"
    assert sha256(path.read_bytes()).hexdigest() == CFG["external_sha256"]
    rows = [line.split() for line in path.read_text().splitlines()[1:] if line.strip()]
    assert len(rows) == 323 and all(len(row) == 13 for row in rows)
    data = pd.DataFrame(rows, columns=FIELDS + ["C", "M", "X"])
    for name, levels in zip(FIELDS, CATEGORIES):
        assert data[name].isin(levels).all()
    profiles = pd.Series(["|".join(row[:10]) for row in rows])
    keep = ~profiles.isin(seen)
    manifest = read("archive_split").sort_values("row")
    np.testing.assert_array_equal(manifest.row, np.arange(1, 324))
    np.testing.assert_array_equal(manifest.profile, profiles)
    np.testing.assert_array_equal(manifest.included, keep)
    assert keep.sum() == 252 and profiles[keep].nunique() == 134
    assert set(profiles[keep]).isdisjoint(seen)
    data["C"] = data.C.astype(int)
    return data[keep]


def support(frame, model):
    """Check novelty before and after the feature map, including the 1978 reference."""
    x = frame.profile.str.split("|", regex=False, expand=True)
    x.columns = FIELDS
    bases = {
        "codes": x.to_numpy(str),
        "varying": x[FIELDS[:-1]].to_numpy(str),
        "model": model["features"].transform(x),
    }
    table = read("count_support").set_index(["split", "reference", "basis"], verify_integrity=True)
    assert len(table) == 12
    for basis, values in bases.items():
        ids = np.unique(values, axis=0, return_inverse=True)[1].ravel()
        for split in ("test", "transfer", "archive"):
            part = frame.split == split
            for ref in ["train", "1978"] if split == "archive" else ["train"]:
                known = frame.split == "train" if ref == "train" else frame.split != "archive"
                new = part & ~np.isin(ids, ids[known])
                row = table.loc[split, ref, basis]
                assert (row.total, row.distinct, row.novel_rows, row.novel_vectors) == (
                    part.sum(),
                    np.unique(ids[part]).size,
                    new.sum(),
                    np.unique(ids[new]).size,
                )
                for name in MODELS:
                    errors = frame.loc[new, name] - frame.loc[new, "y"]
                    close(row["rmse_" + name], np.sqrt((errors**2).mean()))


def residuals(first, data):
    p = first["count"].to_numpy()
    bounds = np.quantile(p, [0.2, 0.4, 0.6, 0.8])
    groups = {"bin": np.searchsorted(bounds, p) + 1, "class": data.zurich.to_numpy()[first.row - 1]}
    for field, labels in groups.items():
        diag = read("count_" + field).set_index(field, verify_integrity=True)
        np.testing.assert_array_equal(diag.index, np.unique(labels))
        for label in diag.index:
            mask = labels == label
            y = first.y.to_numpy()[mask]
            e = y - p[mask]
            close(
                diag.loc[label],
                [len(y), p[mask].mean(), y.mean(), y.var(ddof=1), e.mean(), e.var(ddof=1)],
            )


def predictions(data, groups, train, test, transfer):
    choice = json.loads((OUT / "count_selection.json").read_text())
    for name, file in (
        ("config", ROOT / "config/counts.json"),
        ("protocol", ROOT / "PROTOCOL.md"),
        ("model", OUT / "count.joblib"),
    ):
        assert sha256(file.read_bytes()).hexdigest() == choice[name + "_sha256"], name
    model = joblib.load(OUT / "count.joblib")
    previous = joblib.load(OUT / "refined.joblib")
    blind = read("count_outputs")
    assert set(blind) == {"row", "split", "repeat", "profile", "no_extent", *MODELS}
    assert blind["repeat"].eq(0).all() and len(blind) == 1318
    scored = read("count_predictions")
    assert set(scored.split) == {"train", "test", "transfer", "archive", "nested"}
    assert scored.no_extent.notna().equals(scored.split == "transfer")
    pd.testing.assert_frame_equal(
        scored.loc[scored.split != "nested", blind.columns].reset_index(drop=True),
        blind,
        check_exact=True,
    )
    old = read("refinement_predictions")
    old = old[old.method == "expanded"].set_index(["split", "row"], verify_integrity=True)
    samples = {
        "train": data.iloc[train],
        "test": data.iloc[test],
        "transfer": data.iloc[transfer],
        "archive": archive(set(groups)),
    }
    assert [len(frame) for frame in samples.values()] == [796, 227, 43, 252]
    for split, rows in samples.items():
        frame = scored[scored.split == split].sort_values("row")
        x = rows[FIELDS]
        np.testing.assert_array_equal(frame.row, rows.index + 1)
        np.testing.assert_array_equal(frame.profile, x.agg("|".join, axis=1))
        np.testing.assert_array_equal(frame.y, rows.C)
        close(frame["mean"], data.C.iloc[train].mean())
        close(frame.previous, previous.predict(x))
        close(frame["count"], model.predict(x))
        if split != "archive":
            close(frame.previous, old.loc[split].loc[frame.row, "prediction"])
        if split == "transfer":
            # Remove the width indicator and its products directly in the design.
            columns = model["features"].get_feature_names_out()
            matrix = model["features"].transform(x)
            matrix[:, [s.split("__")[0] == "wide" for s in columns]] = 0
            close(frame.no_extent, model["rate"].predict(matrix))
    outer = read("count_outer")
    nested = scored[scored.split == "nested"].reset_index(drop=True)
    pd.testing.assert_frame_equal(nested[outer.columns], outer, check_dtype=False, check_exact=True)
    np.testing.assert_array_equal(nested.profile, groups[nested.row - 1])
    first = nested[nested["repeat"] == 0]
    close(first.previous, old.loc["nested"].loc[first.row, "prediction"])
    residuals(first, data)
    support(scored[scored.split != "nested"], model)
    return scored


def metrics(frame, label):
    y = frame.y.to_numpy()
    p = frame[label].to_numpy()
    assert np.isfinite(p).all()
    active, multiple = y > 0, y >= 2
    error = p - y
    sq = error**2
    # Fraction of active/inactive pairs ranked correctly, with half credit for ties.
    n = active.sum()
    auc = (rankdata(p)[active].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    return dict(
        n=frame.row.nunique(),
        profiles=frame.profile.nunique(),
        mae=abs(error).mean(),
        rmse=np.sqrt(sq.mean()),
        r2=1 - sq.mean() / y.var(),
        negative=(p < 0).mean(),
        bias=error.mean(),
        auc=auc,
        mean_y=y.mean(),
        mean_p=p.mean(),
        mae_zero=abs(error[~active]).mean(),
        mae_active=abs(error[active]).mean(),
        active=frame.row[active].nunique(),
        multiple=frame.row[multiple].nunique(),
        multiple_fraction=sq[multiple].sum() / sq.sum(),
    )


def intervals(frame, rng):
    # Draw profile multiplicities, retaining all repeats of every sampled observation.
    names, codes = np.unique(frame.profile, return_inverse=True)
    size = len(names)
    draws = rng.integers(size, size=(CFG["paired_bootstrap"], size))
    weights = np.zeros(draws.shape, dtype=int)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    denominator = weights @ np.bincount(codes)
    scores = {}
    for model in MODELS:
        sq = (frame[model] - frame.y).to_numpy() ** 2
        scores[model] = np.r_[
            np.sqrt(sq.mean()), np.sqrt((weights @ np.bincount(codes, weights=sq)) / denominator)
        ]
    for model in ("mean", "previous"):
        diff = scores["count"] - scores[model]
        yield model, [diff[0], *np.percentile(diff[1:], [2.5, 97.5])]


def verify():
    data = read_data()
    groups, train, test, transfer = partitions(data)
    scores = predictions(data, groups, train, test, transfer)
    cv = read("count_cv").melt(id_vars="row", value_name="count")
    cv["y"] = data.C.to_numpy()[cv.row - 1]
    cv["profile"] = groups[cv.row - 1]
    rows = [dict(split="cv", model="count", **metrics(cv, "count"))]
    for split, frame in scores.groupby("split"):
        for label in MODELS + (["no_extent"] if split == "transfer" else []):
            rows.append(dict(split=split, model=label, **metrics(frame, label)))
    repeats = [
        dict(split="nested", repeat=i, model=label, **metrics(frame, label))
        for i, frame in scores[scores.split == "nested"].groupby("repeat")
        for label in MODELS
    ]
    for table, records, keys in (
        ("count_metrics", rows, ["split", "model"]),
        ("count_repeats", repeats, ["split", "repeat", "model"]),
    ):
        pd.testing.assert_frame_equal(
            pd.DataFrame(records).set_index(keys).sort_index(),
            read(table).set_index(keys, verify_integrity=True).sort_index(),
            rtol=1e-10,
            atol=1e-12,
        )
    rng = np.random.default_rng(CFG["seed"] + 1)
    saved = read("count_intervals").set_index(["split", "reference"], verify_integrity=True)
    assert len(saved) == 8
    for split in ("test", "transfer", "archive", "nested"):
        for ref, values in intervals(scores[scores.split == split], rng):
            close(saved.loc[(split, ref), ["delta", "low", "high"]], values)
    print("Verified forecasts for 1,318 rows, profile overlap, residuals, metrics and intervals.")


if __name__ == "__main__":
    verify()
