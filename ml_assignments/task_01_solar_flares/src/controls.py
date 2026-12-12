"""Linear controls and response transformations for 24-hour C-class flare counts."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)

from data import CATEGORIES, FIELDS, OUT, REFERENCE, C, folds, partitions, read_data

FIXED = {"mean": "constant", "ols": "additive", "physical": "physical", "pairs": "pairs"}
MODELS = [*FIXED, "ridge", "lasso", "enet", "raw", "sqrt", "log"]


def interactions(x):
    """Relate penumbrae at both ends of a group and spot asymmetry to activity."""
    both = x.zurich.isin(["D", "E", "F"])
    return np.column_stack(
        [
            both & x.evolution.eq("3"),
            both & x.previous.isin(["2", "3"]),
            x.largest.isin(["A", "K"]) & x.activity.eq("2"),
        ]
    ).astype(float)


def pipeline(name, basis, alpha):
    if name == "mean":
        return DummyRegressor(strategy="mean")
    encode = OneHotEncoder(categories=CATEGORIES, drop=REFERENCE, sparse_output=False)
    if basis == "physical":
        encode = FeatureUnion([("codes", encode), ("activity", FunctionTransformer(interactions))])
    steps = [encode]
    if basis == "pairs":
        # A binary indicator already equals its square.
        steps.append(PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))
    sparse = dict(alpha=alpha, max_iter=50000, tol=1e-8)
    if name in FIXED:
        reg = LinearRegression()
    elif name == "lasso":
        reg = Lasso(**sparse)
    elif name == "enet":
        reg = ElasticNet(l1_ratio=C["elastic_l1_ratio"], **sparse)
    else:
        reg = Ridge(alpha=alpha, solver="svd")
    return make_pipeline(*steps, VarianceThreshold(), StandardScaler(), reg)


def candidates(name):
    if name in FIXED:
        return [(FIXED[name], 0.0)]
    bases = ["additive", "pairs"] if name in ("ridge", "lasso", "enet") else ["additive"]
    grid = C["sparse_alpha"] if name in ("lasso", "enet") else C["ridge_alpha"]
    return product(bases, grid)


def target(name, y):
    if name == "sqrt":
        return np.sqrt(y)
    if name == "log":
        return np.log1p(y)
    return y


def inverse(name, z):
    if name == "sqrt":
        return np.maximum(z, 0) ** 2
    if name == "log":
        return np.expm1(z)
    return z


def select(train, blocks):
    """Compare pooled errors in counts. Keep one out-of-fold prediction per row."""
    x, y = train[FIELDS], train.C.to_numpy()
    search, winners = [], {}
    for name in MODELS:
        best = np.inf
        for basis, alpha in candidates(name):
            z = np.full(len(train), np.nan)
            train_sse, n = 0.0, 0
            for a, b in blocks:
                fit = pipeline(name, basis, alpha).fit(x.iloc[a], target(name, y[a]))
                z[b] = fit.predict(x.iloc[b])
                residual = inverse(name, fit.predict(x.iloc[a])) - y[a]
                train_sse += residual @ residual
                n += len(a)
            rmse = np.sqrt(np.mean((inverse(name, z) - y) ** 2))
            if not np.isfinite(rmse):
                raise ValueError(f"Incomplete or invalid validation predictions for {name}")
            search.append(
                dict(
                    model=name,
                    basis=basis,
                    alpha=alpha,
                    rmse=rmse,
                    train_rmse=np.sqrt(train_sse / n),
                )
            )
            if rmse < best:
                best = rmse
                winners[name] = (basis, alpha, z)
    return winners, pd.DataFrame(search)


def run(data, train_only=True):
    profiles, train, test, transfer = partitions(data)
    blocks = folds(np.arange(len(train)), profiles[train])
    sample = data.iloc[train]
    winners, search = select(sample, blocks)
    subsets = {"train": train, "cv": train}
    if not train_only:
        subsets.update(test=test, transfer=transfer)
    scores, forecasts = [], []
    for name, (basis, alpha, cv) in winners.items():
        fit = pipeline(name, basis, alpha).fit(sample[FIELDS], target(name, sample.C.to_numpy()))
        for split, rows in subsets.items():
            subset = data.iloc[rows]
            y = subset.C.to_numpy()
            z = cv if split == "cv" else fit.predict(subset[FIELDS])
            p = inverse(name, z)
            error = p - y
            forecasts.append(
                pd.DataFrame(dict(model=name, split=split, row=rows + 1, y=y, prediction=p, z=z))
            )
            scores.append(
                dict(
                    model=name,
                    split=split,
                    n=len(y),
                    mae=np.abs(error).mean(),
                    rmse=np.sqrt(np.mean(error**2)),
                    r2=r2_score(y, p),
                    negative=np.mean(p < 0),
                    bias=error.mean(),
                    basis=basis,
                    alpha=alpha,
                )
            )
    return pd.DataFrame(scores), search, pd.concat(forecasts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Print training and CV scores without evaluating held-out rows or writing files.",
    )
    args = parser.parse_args()
    scores, search, predictions = run(read_data(), args.train_only)
    if not args.train_only:
        OUT.mkdir(exist_ok=True)
        for name, table in (("metrics", scores), ("search", search), ("predictions", predictions)):
            table.to_csv(OUT / f"control_{name}.csv", index=False)
    print(scores.to_string(index=False, float_format="{:.6g}".format))


if __name__ == "__main__":
    main()
