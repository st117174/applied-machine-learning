"""Fold-local categorical designs, regression estimators and response scales."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import lstsq
from sklearn.base import BaseEstimator, TransformerMixin, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from data import C, CATEGORIES, REFERENCE, FIELDS


class Indicators(TransformerMixin, BaseEstimator):
    def __init__(self, physical=False):
        self.physical = physical

    def fit(self, X, y=None):
        self.encoder_ = OneHotEncoder(categories=CATEGORIES, drop=REFERENCE, sparse_output=False).fit(X[FIELDS])
        return self

    def transform(self, X):
        matrix = self.encoder_.transform(X[FIELDS])
        if not self.physical:
            return matrix
        extended = X.zurich.isin(list("DEF"))
        return np.column_stack([matrix, extended & (X.evolution == "3"),
                                extended & (X.previous != "1"), (X.historical == "1") & (X.area == "2")])

    def get_feature_names_out(self, input_features=None):
        names = self.encoder_.get_feature_names_out(FIELDS)
        if self.physical:
            names = np.r_[names, ["DEF_growth", "DEF_priorM", "history_large"]]
        return names


class LeastSquares(RegressorMixin, BaseEstimator):
    """Minimum-norm OLS with a fixed relative singular-value cutoff."""
    def fit(self, X, y):
        self.intercept_ = np.mean(y)
        self.center_ = X.mean(axis=0)
        self.coef_ = lstsq(X - self.center_, y - self.intercept_, cond=1e-10)[0]
        self.intercept_ -= self.center_ @ self.coef_
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


@dataclass(frozen=True)
class Spec:
    family: str
    basis: str = "add"
    alpha: float = 0.0
    target: str = "raw"

    @property
    def key(self):
        return f"{self.family}/{self.basis}/{self.alpha:g}/{self.target}"

    @property
    def label(self):
        return self.family if self.family != "ols" else "ols_" + self.basis


def candidates():
    result = [Spec("mean")] + [Spec("ols", basis) for basis in ("add", "physical", "pair")]
    for family in ("ridge", "lasso", "enet"):
        for basis in ("add", "pair"):
            for alpha in C["ridge_alpha" if family == "ridge" else "sparse_alpha"]:
                result.append(Spec(family, basis, alpha))
    for target in ("sqrt", "log"):
        result.extend(Spec("ridge", "add", a, target) for a in C["ridge_alpha"])
    return result


def design(basis):
    steps = [("indicators", Indicators(physical=basis == "physical"))]
    if basis == "pair":
        steps.append(("pairs", PolynomialFeatures(2, interaction_only=True, include_bias=False)))
    steps.extend([("nonconstant", VarianceThreshold()), ("scale", StandardScaler())])
    return Pipeline(steps)


def estimator(spec):
    if spec.family == "mean":
        return DummyRegressor()
    if spec.family == "ols":
        return LeastSquares()
    if spec.family == "ridge":
        return Ridge(alpha=spec.alpha, solver="cholesky")
    if spec.family == "lasso":
        return Lasso(alpha=spec.alpha, max_iter=30000, tol=1e-6)
    return ElasticNet(alpha=spec.alpha, l1_ratio=C["elastic_l1_ratio"], max_iter=30000, tol=1e-6)


def forward(y, target):
    return np.sqrt(y) if target == "sqrt" else np.log1p(y) if target == "log" else y


def inverse(z, target):
    return np.maximum(z, 0) ** 2 if target == "sqrt" else np.expm1(z) if target == "log" else z


def fit_pipeline(X, y, spec):
    return Pipeline([("basis", design(spec.basis)), ("reg", estimator(spec))]).fit(X, forward(y, spec.target))
