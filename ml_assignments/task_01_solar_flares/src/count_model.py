"""Linear count forecasts with common morphology indicators and nonnegative effects."""

import json
import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORIES, FIELDS, ROOT

CFG = json.loads((ROOT / "config/counts.json").read_text())


@dataclass(frozen=True)
class Setting:
    basis: str
    loss: str
    penalty: float

    @property
    def key(self):
        return f"{self.basis}/{self.loss}/{self.penalty:g}"


def grid():
    return [Setting(*v) for v in product(CFG["bases"], CFG["losses"], CFG["penalties"])]


class Morphology(TransformerMixin, BaseEstimator):
    """Fixed unions of disjoint levels of the UCI codebook."""

    def __init__(self, basis="structure", share_extent=True):
        self.basis = basis
        self.share_extent = share_extent

    def fit(self, X, y=None):
        self.encoder_ = OneHotEncoder(categories=CATEGORIES, sparse_output=False).fit(
            X[FIELDS]
        )
        self.feature_names_in_ = self.encoder_.feature_names_in_
        self.names_ = np.array(list(self._values(X)))
        return self

    def _values(self, X):
        bits = dict(
            zip(
                self.encoder_.get_feature_names_out(),
                self.encoder_.transform(X[FIELDS]).T,
            )
        )

        def union(field, codes):
            return sum(bits[field + "_" + c] for c in codes)

        wide = union("zurich", "EF" if self.share_extent else "E")
        if self.basis == "levels":
            data = {k: v for k, v in bits.items() if k not in ("zurich_E", "zurich_F")}
            data["wide"] = wide
            return data
        data = {
            "penumbra": union("zurich", "CDEF"),
            "both": union("zurich", "DEF"),
            "wide": wide,
            "mature": union("largest", "SAHK"),
            "asymmetric": union("largest", "AK"),
            "large_spot": union("largest", "HK"),
            "filled": union("distribution", "IC"),
            "compact": bits["distribution_C"],
            "steady": bits["activity_2"],
            "decay": bits["evolution_1"],
            "growth": bits["evolution_3"],
            "prior": union("previous", "23"),
            "high_prior": bits["previous_3"],
        }
        for field in ("historical", "this_pass", "area", "spot_area"):
            for code in "12":
                key = field + "_" + code
                data[key] = bits[key]
        if self.basis == "links":
            for k, h in product(
                ("both", "wide", "asymmetric", "filled"), ("steady", "prior", "growth")
            ):
                data[k + "__" + h] = data[k] * data[h]
            for k in ("asymmetric", "filled", "area_2"):
                data["both__" + k] = data["both"] * data[k]
        elif self.basis != "structure":
            raise ValueError(self.basis)
        return data

    def transform(self, X):
        return np.column_stack(list(self._values(X).values()))

    def get_feature_names_out(self, input_features=None):
        return self.names_


def design_matrix(basis):
    return Pipeline(
        [("morphology", Morphology(basis)), ("varying", VarianceThreshold())]
    )


class PositiveMean(RegressorMixin, BaseEstimator):
    """Ridge on standardised predictors with a positive raw intercept.

    Optimise using the raw intercept b and the standardised slopes w.
    In centred coordinates the intercept is b + (mean / scale) @ w.
    """

    def __init__(self, loss="quadratic", penalty=0.1):
        self.loss = loss
        self.penalty = penalty

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.scaler_ = StandardScaler().fit(X)
        self.n_features_in_ = X.shape[1]
        z = self.scaler_.transform(X)
        ratio = self.scaler_.mean_ / self.scaler_.scale_
        # Equal algebraically. Direct division keeps absent indicators exactly zero.
        scaled = X / self.scaler_.scale_
        assert np.allclose(z + ratio, scaled, atol=1e-14)
        a = np.column_stack((np.ones(len(X)), scaled))
        floor = CFG["min_intercept"]
        n, p = a.shape
        if self.loss == "quadratic":
            ridge = np.sqrt(n * self.penalty) * np.eye(p)[1:]
            coef, _ = nnls(
                np.vstack((a, ridge)),
                np.r_[y - floor, np.zeros(p - 1)],
                maxiter=100 * p,
            )
            coef[0] += floor
        elif self.loss == "poisson":

            def objective(v):
                mu = np.einsum("ij,j->i", a, v)
                val = (mu - y * np.log(mu)).mean() + 0.5 * self.penalty * (
                    v[1:] @ v[1:]
                )
                grad = np.einsum("i,ij->j", 1 - y / mu, a) / n
                grad[1:] += self.penalty * v[1:]
                return val, grad

            opt = minimize(
                objective,
                np.r_[max(y.mean(), floor), np.zeros(p - 1)],
                jac=True,
                method="L-BFGS-B",
                bounds=[(floor, None)] + [(0, None)] * (p - 1),
                options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 3000, "maxls": 80},
            )
            bounds = np.r_[floor, np.zeros(p - 1)]
            err = np.max(np.abs(opt.x - np.maximum(opt.x - opt.jac, bounds)))
            if not opt.success or err > 2e-5:
                # A line search can terminate early at an active bound.
                with warnings.catch_warnings():
                    # SLSQP projects trial points before evaluating the objective.
                    warnings.filterwarnings(
                        "ignore",
                        message="Values in x were outside bounds during a minimize step",
                        category=RuntimeWarning,
                    )
                    opt = minimize(
                        objective,
                        opt.x,
                        jac=True,
                        method="SLSQP",
                        bounds=[(floor, None)] + [(0, None)] * (p - 1),
                        options={"ftol": 1e-14, "maxiter": 1000},
                    )
            if not opt.success:
                raise RuntimeError(opt.message)
            coef = opt.x
        else:
            raise ValueError(self.loss)
        lb = np.r_[floor, np.zeros(p - 1)]
        if not np.all(np.isfinite(coef)) or np.min(coef - lb) < -1e-10:
            raise ArithmeticError(
                f"Infeasible solution: {self.loss} {self.penalty} {coef}"
            )
        # Remove roundoff at an active coefficient bound. Predictions are never clipped.
        coef = np.maximum(coef, lb)
        self.raw_intercept_ = coef[0]
        self.coef_ = coef[1:]
        self.raw_slopes_ = self.coef_ / self.scaler_.scale_
        self.intercept_ = self.raw_intercept_ + ratio @ self.coef_
        mu = np.einsum("ij,j->i", a, coef)
        score = mu - y if self.loss == "quadratic" else 1 - y / mu
        grad = np.einsum("i,ij->j", score, a) / n
        grad[1:] += self.penalty * coef[1:]
        self.optimality_ = np.max(np.abs(coef - np.maximum(coef - grad, lb)))
        if self.optimality_ > 1e-4:
            raise ArithmeticError(f"Projected gradient too large: {self.optimality_}")
        return self

    def predict(self, X):
        return self.raw_intercept_ + np.einsum("ij,j->i", X, self.raw_slopes_)


def pipeline(setting):
    return Pipeline(
        [
            ("features", design_matrix(setting.basis)),
            ("rate", PositiveMean(setting.loss, setting.penalty)),
        ]
    )
