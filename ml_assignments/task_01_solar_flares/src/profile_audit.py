"""Describe profile variation, design rank and Ridge errors on the fitted scales."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import FIELDS, OUT, REFERENCE, ROOT, folds, partitions, read_data
from models import candidates, design, fit_pipeline, forward, inverse


def profile_noise(sample, split):
    """Bounds within the observed sample, using each profile's own outcomes."""
    grouped = sample.groupby(FIELDS)["C"]
    stats = grouped.agg(["size", "mean", "nunique"])
    weights = stats["size"] - 1
    df = weights.sum()
    y = sample["C"]
    sse = ((y - grouped.transform("mean")) ** 2).sum()
    sst = ((y - y.mean()) ** 2).sum()
    # Singleton profiles have no within-profile degrees of freedom.
    pooled = sse / df
    mean = np.average(stats["mean"], weights=weights)
    np.testing.assert_allclose(sse, (weights * grouped.var(ddof=1)).sum())
    return dict(
        split=split,
        n=len(y),
        profiles=len(stats),
        repeated=(weights > 0).sum(),
        conflicting=(stats["nunique"] > 1).sum(),
        df=df,
        sse=sse,
        sst=sst,
        rmse_floor=np.sqrt(sse / len(y)),
        r2_ceiling=1 - sse / sst,
        weighted_variance=pooled,
        weighted_mean=mean,
        ratio=pooled / mean,
    )


def scale_errors(data, train, groups):
    """Refit the three selected Ridge models without reversing clipped predictions."""
    selected = json.loads((OUT / "selection.json").read_text())["finalists"]
    specs = {s.key: s for s in candidates() if s.family == "ridge" and s.basis == "add"}
    predictions = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    cv = predictions[
        (predictions.split == "cv") & predictions.model.str.startswith("scale_")
    ]
    saved = cv.pivot(index="row", columns="model", values="prediction")
    np.testing.assert_array_equal(saved.index, train + 1)
    X, y = data[FIELDS], data["C"].to_numpy(dtype=float)
    blocks = folds(train, groups)
    bins = (
        pd.qcut(saved["scale_raw"], 5, labels=False, duplicates="drop").to_numpy() + 1
    )
    for scale in ("raw", "sqrt", "log"):
        label = "scale_" + scale
        spec = specs[selected[label]]
        assert spec.target == scale
        z = np.full(len(data), np.nan)
        for a, b in blocks:
            fit = fit_pipeline(X.iloc[a], y[a], spec)
            z[b] = fit.predict(X.iloc[b])
        np.testing.assert_allclose(
            inverse(z[train], scale), saved[label], rtol=1e-10, atol=1e-12
        )
        for k in np.unique(bins):
            idx = train[bins == k]
            residual = forward(y[idx], scale) - z[idx]
            yield dict(
                scale=scale,
                alpha=spec.alpha,
                bin=k,
                n=len(idx),
                mean_y=y[idx].mean(),
                variance_y=y[idx].var(ddof=1),
                mean_residual=residual.mean(),
                variance_residual=residual.var(ddof=1),
                negative_z=(z[idx] < 0).sum(),
            )


def design_ranks(X):
    """Count constant and dependent columns before adding the intercept."""
    for basis in ("add", "physical", "pair"):
        pipeline = design(basis)
        matrix = pipeline.fit_transform(X)
        keep = pipeline["nonconstant"].get_support()
        names = pipeline[:-2].get_feature_names_out()
        if basis == "physical":
            retained = set(names[keep])
            assert ("history_large" in retained) == bool(
                ((X.historical == "1") & (X.area == "2")).any()
            )
        yield dict(
            basis=basis,
            initial=len(keep),
            constants=(~keep).sum(),
            columns=matrix.shape[1],
            rank=np.linalg.matrix_rank(matrix),
            history_large_removed="history_large" in names[~keep],
        )


def quality_checks(data, train):
    """Check code support and compare observations with the published frequency table."""
    records = []

    def count(split, check, mask, documented=None):
        hits = mask.index[mask]
        records.append(
            dict(
                split=split,
                check=check,
                count=len(hits),
                documented=documented,
                first_row=int(hits[0]) + 1 if len(hits) else None,
            )
        )

    # Observation numbers start at one after the file header.
    names = (ROOT / "data/flare.names").read_text()
    table = names.rsplit("flare.data2:", 1)[1].strip().splitlines()
    values = list(map(int, table[0].split()[:-1]))
    for line in table[1:]:
        level = line.lstrip()[0]
        frequencies = list(map(int, line.split()[2:]))
        assert sum(frequencies[:-1]) == frequencies[-1] == len(data)
        assert set(data[level]).issubset(values)
        for value, expected in zip(values, frequencies[:-1], strict=True):
            mask = data[level] == value
            if mask.sum() != expected or (level == "C" and value == 0):
                count("all", f"{level}_equals_{value}", mask, expected)

    count("all", "zero_input_code", data[FIELDS].eq("0").any(axis=1))
    count("all", "zurich_A", data.zurich == "A")
    count("all", "spot_area_1", data.spot_area == "1")
    count(
        "all", "history_no_pass_yes", (data.historical == "2") & (data.this_pass == "1")
    )
    count("all", "C_zero_with_M_or_X", (data.C == 0) & ((data.M > 0) | (data.X > 0)))

    sample = data.iloc[train]
    count(
        "train",
        "C_zero_with_M_or_X",
        (sample.C == 0) & ((sample.M > 0) | (sample.X > 0)),
    )
    count(
        "train", "reference_profile", sample[FIELDS].eq(REFERENCE, axis=1).all(axis=1)
    )
    count("train", "zurich_H", sample.zurich == "H")
    count(
        "train",
        "H_distribution_X_mismatch",
        (sample.zurich == "H") ^ (sample.distribution == "X"),
    )
    count("train", "zurich_B", sample.zurich == "B")
    count(
        "train",
        "B_largest_X_mismatch",
        (sample.zurich == "B") ^ (sample.largest == "X"),
    )
    count("train", "history_large", (sample.historical == "1") & (sample.area == "2"))
    return pd.DataFrame(records).astype({"documented": "Int64", "first_row": "Int64"})


def run():
    data = read_data()
    groups, train, test, transfer = partitions(data)
    samples = {"train": train, "test": test, "transfer": transfer}
    tables = {
        "noise": pd.DataFrame(
            profile_noise(data.iloc[idx], k) for k, idx in samples.items()
        ),
        "scales": pd.DataFrame(scale_errors(data, train, groups)),
        "design": pd.DataFrame(design_ranks(data.iloc[train][FIELDS])),
        "quality": quality_checks(data, train),
    }
    for name, table in tables.items():
        table.to_csv(OUT / f"profile_{name}.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
