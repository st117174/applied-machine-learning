"""Constrained linear fits for first and additional C-class events."""

import json
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import brentq, nnls
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORIES, FIELDS, ROOT

PLAN = json.loads((ROOT / "config/components.json").read_text())
GRID = list(product(PLAN["designs"], PLAN["penalties"]))
TARGETS = ("occurrence", "excess", "count")


def responses(y):
    first = (y >= 1).astype(float)
    return np.column_stack([first, y - first, y])


def indicators(x, encoder):
    """Unions of mutually exclusive levels remain binary."""
    values = dict(zip(encoder.get_feature_names_out(), encoder.transform(x[FIELDS]).T))

    def level(field, codes):
        return sum(values[f"{field}_{v}"] for v in codes)

    result = {
        "bipolar_penumbra": level("zurich", "CDEF"),
        "both": level("zurich", "DEF"),
        "wide": level("zurich", "EF"),
        "steady": level("activity", "2"),
        "prior": level("previous", "23"),
        "strong_prior": level("previous", "3"),
        "growth": level("evolution", "3"),
        "mature": level("largest", "SAHK"),
        "large": level("largest", "HK"),
        "asymmetric": level("largest", "AK"),
        "large_asymmetric": level("largest", "K"),
        "interior": level("distribution", "IC"),
        "compact": level("distribution", "C"),
        "historical": level("historical", "1"),
        "pass": level("this_pass", "1"),
        "area": level("area", "2"),
        "spot_area": level("spot_area", "2"),
    }
    for k, v in values.items():
        if k not in ("zurich_E", "zurich_F"):
            result["code_" + k] = v
    result["code_zurich_EF"] = result["wide"]
    return result


def terms(bits, design):
    if design in ("levels", "level_pairs"):
        main = {k: v for k, v in bits.items() if k.startswith("code_")}
        if design == "level_pairs":
            for k, j in combinations(list(main), 2):
                main[k + "__" + j] = main[k] * main[j]
        return main
    n = {"ends": 3, "persistence": 4, "activity": 7, "structure": 17, "cross": 17, "pairs": 17}[
        design
    ]
    keys = list(bits)[:n]
    result = {k: bits[k] for k in keys}
    if design in ("persistence", "activity", "cross"):
        interactions = product(keys[:3], keys[3:])
    elif design == "pairs":
        interactions = combinations(keys, 2)
    else:
        interactions = ()
    for k, j in interactions:
        result[k + "__" + j] = bits[k] * bits[j]
    return result


def independent_columns(features):
    """Drop only constant or exactly repeated training columns."""
    used = set()
    for name, column in features.items():
        key = np.packbits(column.astype(bool)).tobytes()
        if column.min() != column.max() and key not in used:
            used.add(key)
            yield name


def matrix(columns, names, n):
    if not names:
        return np.ones((n, 1))
    return np.column_stack([np.ones(n), *(columns[key] for key in names)])


def normal_equations(x, y, weights=None):
    """Standardise the slopes, retaining the uncentred intercept as a constraint."""
    n = len(x)
    if x.shape[1] == 1:
        return np.ones((1, 1)), np.average(y, axis=0, weights=weights)[None, :], np.ones(1)
    scaler = StandardScaler().fit(x[:, 1:])
    z = scaler.transform(x[:, 1:])
    scale = np.r_[1.0, scaler.scale_]
    # The intercept in the centred basis is b + sum_j beta_j * mean_j.
    basis = np.column_stack([np.ones(n), z + scaler.mean_ / scaler.scale_])
    # Compute in raw coordinates to avoid cancellation for absent levels.
    assert np.allclose(basis, x / scale, rtol=1e-12, atol=1e-12)
    transpose = x.T if weights is None else x.T * weights
    return transpose @ x / n, transpose @ y / n, scale


def solve(gram, rhs, scale, penalty, bounded):
    """Solve penalised least squares with nonnegative slopes and intercept.

    Columns of rhs are separate responses. A true entry in bounded marks
    a probability fit, whose coefficients must also sum to at most one.
    """
    diagonal = penalty * scale**2
    diagonal[0] = 0.0
    hessian = gram + np.diag(diagonal)
    upper = cholesky(hessian)
    transformed = solve_triangular(upper.T, rhs, lower=True)
    unit = solve_triangular(upper.T, np.ones(len(gram)), lower=True)
    out = []
    for h, z, limit in zip(rhs.T, transformed.T, bounded, strict=True):
        # Raising the multiplier subtracts the same amount from each raw score.
        def fit(multiplier):
            return nnls(upper, z - multiplier * unit, maxiter=100 * len(h))[0]

        dual = 0.0
        c = fit(0.0)
        if limit and c.sum() > 1 + 1e-12:
            dual = brentq(lambda v: fit(v).sum() - 1.0, 0.0, h.max(), xtol=1e-14)
            c = fit(dual)
        gradient = hessian @ c - h + dual
        if not (
            np.all(np.isfinite(c))
            and np.min(c) >= -1e-10
            and (not limit or c.sum() <= 1 + 1e-9)
            and np.max(np.abs(np.minimum(c, gradient))) < 1e-8
        ):
            raise ArithmeticError("Coefficient constraints or optimality check failed")
        out.append(np.maximum(c, 0))
    return np.column_stack(out)


@dataclass
class Fit:
    design: str
    penalty: float
    names: list
    coef: np.ndarray
    scale: np.ndarray

    def predict(self, bits):
        x = matrix(terms(bits, self.design), self.names, len(bits["wide"]))
        return x @ self.coef


@dataclass
class Forecast:
    encoder: OneHotEncoder
    models: dict

    def components(self, x):
        bits = indicators(x, self.encoder)
        return np.column_stack([self.models[key].predict(bits) for key in TARGETS])

    def predict(self, x):
        return self.components(x)[:, :2].sum(axis=1)


def encoding(x):
    return OneHotEncoder(categories=CATEGORIES, sparse_output=False).fit(x[FIELDS])


def refit(x, y, settings, omit=None, weights=None, grid=GRID):
    """Refit at fixed settings, optionally removing one coefficient per component."""
    encoder = encoding(x)
    bits = indicators(x, encoder)
    targets = responses(y)
    fits = {}
    for j, key in enumerate(TARGETS):
        design, penalty = grid[settings[j]]
        columns = terms(bits, design)
        names = [name for name in independent_columns(columns) if not omit or omit.get(key) != name]
        mat = matrix(columns, names, len(x))
        gram, rhs, scale = normal_equations(mat, targets[:, j : j + 1], weights)
        coef = solve(gram, rhs, scale, penalty, [j == 0])[:, 0]
        fits[key] = Fit(design, penalty, names, coef, scale)
    return Forecast(encoder, fits)


def candidates(x, y, validation):
    """One row per validation case, one column per setting and response."""
    encoder = encoding(x)
    train = indicators(x, encoder)
    valid = indicators(validation, encoder)
    result = []
    for design in PLAN["designs"]:
        columns = terms(train, design)
        names = list(independent_columns(columns))
        a = matrix(columns, names, len(x))
        b = matrix(terms(valid, design), names, len(validation))
        gram, rhs, scale = normal_equations(a, responses(y))
        for penalty in PLAN["penalties"]:
            result.append(b @ solve(gram, rhs, scale, penalty, [True, False, False]))
    return np.stack(result, axis=1)
