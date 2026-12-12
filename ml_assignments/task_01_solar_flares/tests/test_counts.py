"""Independent checks of the count fit, nested splits and the exported forecast."""

import json
import unittest
from hashlib import sha256
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from count_model import CFG, Morphology, PositiveMean
from data import CATEGORIES, FIELDS, OUT, ROOT, read_data
from models import design


def table(name):
    return pd.read_csv(OUT / f"count_{name}.csv", float_precision="round_trip")


def indicators(frame, basis):
    """Derive reference columns directly from the ten codes, without one-hot encoding."""
    if basis == "levels":
        values = {
            f"{field}_{code}": frame[field] == code
            for field, codes in zip(FIELDS, CATEGORIES)
            for code in codes
            if (field, code) not in {("zurich", "E"), ("zurich", "F")}
        }
        values["wide"] = frame.zurich.isin(["E", "F"])
        return pd.DataFrame(values, dtype=float)

    values = {
        "penumbra": frame.zurich.isin(list("CDEF")),
        "both": frame.zurich.isin(list("DEF")),
        "wide": frame.zurich.isin(list("EF")),
        "mature": frame.largest.isin(list("SAHK")),
        "asymmetric": frame.largest.isin(list("AK")),
        "large_spot": frame.largest.isin(list("HK")),
        "filled": frame.distribution.isin(list("IC")),
        "compact": frame.distribution == "C",
        "steady": frame.activity == "2",
        "decay": frame.evolution == "1",
        "growth": frame.evolution == "3",
        "prior": frame.previous != "1",
        "high_prior": frame.previous == "3",
    }
    for field in ("historical", "this_pass", "area", "spot_area"):
        for code in "12":
            values[f"{field}_{code}"] = frame[field] == code
    if basis == "links":
        for left in ("both", "wide", "asymmetric", "filled"):
            for right in ("steady", "prior", "growth"):
                values[f"{left}__{right}"] = values[left] & values[right]
        for right in ("asymmetric", "filled", "area_2"):
            values[f"both__{right}"] = values["both"] & values[right]
    return pd.DataFrame(values, dtype=float)


def splits(rows, profiles):
    """Reconstruct fold memberships from the recorded protocol and original inputs."""
    for r, seed in enumerate(CFG["cv_seeds"]):
        cv = GroupKFold(
            n_splits=CFG["blocks"], shuffle=seed is not None, random_state=seed
        )
        for k, (a, b) in enumerate(cv.split(rows, groups=profiles[rows])):
            yield r, k, rows[a], rows[b]


class TestCountFit(unittest.TestCase):
    def test_optimum_by_feasible_differences(self):
        # The second covariate has a negative effect and must hit the lower bound.
        x = np.array(list(product([0.0, 1.0], repeat=3)))
        y = 2 + 5 * x[:, 0] - x[:, 1] + 2 * x[:, 2]
        scaled = x / x.std(axis=0)
        for loss in CFG["losses"]:
            with self.subTest(loss=loss):
                model = PositiveMean(loss, penalty=0.1).fit(x, y)
                theta = np.r_[model.raw_intercept_, model.coef_]
                self.assertGreater(theta[0], CFG["min_intercept"])
                self.assertGreater(theta[1], 0)
                self.assertLess(abs(theta[2]), 1e-8)
                self.assertGreater(theta[3], 0)

                def risk(t):
                    mu = t[0] + scaled @ t[1:]
                    error = (
                        (mu - y) ** 2 / 2
                        if loss == "quadratic"
                        else mu - y * np.log(mu)
                    )
                    return error.mean() + 0.05 * np.dot(t[1:], t[1:])

                step = 1e-5
                for j, d in enumerate(step * np.eye(len(theta))):
                    if j == 2:
                        self.assertGreater((risk(theta + d) - risk(theta)) / step, 0)
                    else:
                        slope = (risk(theta + d) - risk(theta - d)) / (2 * step)
                        self.assertAlmostEqual(slope, 0.0, delta=2e-6)

    def test_intercept_floor_without_events(self):
        x = np.eye(4)
        for loss in CFG["losses"]:
            fit = PositiveMean(loss, 1.0).fit(x, np.zeros(len(x)))
            np.testing.assert_allclose(fit.predict(x), CFG["min_intercept"], atol=1e-12)


class TestCountStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = read_data()
        cls.X = data[FIELDS]
        cls.profiles = np.array(["|".join(row) for row in cls.X.to_numpy()])
        registry = pd.read_csv(OUT / "splits.csv").set_index("row").sort_index()
        np.testing.assert_array_equal(registry.index, np.arange(1, len(data) + 1))
        np.testing.assert_array_equal(registry.profile, cls.profiles)
        cls.train = np.flatnonzero(registry.split == "train")
        cls.y = np.full(len(data), np.nan)
        cls.y[cls.train] = data.C.iloc[cls.train]
        cls.folds = list(splits(cls.train, cls.profiles))
        cls.outer = table("outer")
        cls.choices = table("choices").set_index("outer", verify_integrity=True)
        cls.selection = json.loads((OUT / "count_selection.json").read_text())
        cls.search = table("search")
        cls.winners = cls.choices.selected.to_dict()
        cls.winners[-1] = cls.selection["selected"]
        cls.features = {
            name: indicators(cls.X, name).to_numpy() for name in CFG["bases"]
        }

    def refit(self, outer, a, b):
        """Use only the fitting rows to remove constants and estimate slopes."""
        basis, loss, penalty = self.winners[outer].split("/")
        matrix = self.features[basis]
        use = np.ptp(matrix[a], axis=0) > 0
        fit = PositiveMean(loss, float(penalty)).fit(matrix[a][:, use], self.y[a])
        self.assertTrue(np.all(fit.coef_ >= 0))
        self.assertGreaterEqual(fit.raw_intercept_, CFG["min_intercept"])
        return fit.predict(matrix[b][:, use])

    def test_outer_holdouts_and_paired_predictions(self):
        self.assertEqual(len(self.folds), 15)
        self.assertEqual(set(self.choices.index), set(range(15)))
        self.assertEqual(set(self.outer.outer), set(range(15)))
        self.assertFalse(self.outer.duplicated(["repeat", "row"]).any())
        self.assertNotIn("F", self.X.zurich.iloc[self.train].values)
        outside = np.setdiff1d(np.arange(len(self.X)), self.train)
        self.assertTrue(
            set(self.profiles[outside]).isdisjoint(self.profiles[self.train])
        )
        for i, (r, k, a, b) in enumerate(self.folds):
            with self.subTest(outer=i):
                self.assertTrue(set(self.profiles[a]).isdisjoint(self.profiles[b]))
                info = self.choices.loc[i]
                self.assertEqual(
                    (info["repeat"], info.fold, info.n_train, info.n_valid),
                    (r, k, len(a), len(b)),
                )
                part = self.outer.loc[self.outer.outer == i].sort_values("row")
                np.testing.assert_array_equal(part.row, b + 1)
                self.assertTrue((part["repeat"].eq(r) & part.fold.eq(k)).all())
                np.testing.assert_array_equal(part.y, self.y[b])
                np.testing.assert_allclose(part["mean"], self.y[a].mean())
                np.testing.assert_allclose(
                    part["count"], self.refit(i, a, b), atol=1e-6
                )
                prior = make_pipeline(
                    design(info.prior_basis),
                    ElasticNet(
                        alpha=info.prior_alpha,
                        l1_ratio=info.prior_ratio,
                        tol=1e-7,
                        max_iter=50000,
                    ),
                ).fit(self.X.iloc[a], self.y[a])
                np.testing.assert_allclose(
                    part.previous, prior.predict(self.X.iloc[b]), atol=1e-7
                )

    def test_grid_and_selection(self):
        keys = [
            f"{b}/{loss}/{p:g}"
            for b, loss, p in product(CFG["bases"], CFG["losses"], CFG["penalties"])
        ]
        self.assertEqual(len(set(keys)), 48)
        self.assertEqual(self.selection["candidates"], len(keys))
        self.assertEqual(self.selection["procedures"], 15)
        self.assertEqual(set(self.search.outer), set(self.winners))
        self.assertTrue(self.search.projected_gradient.between(0, 1e-4).all())
        scores = self.search[["rmse_0", "rmse_1", "rmse_2"]].to_numpy()
        self.assertTrue(np.isfinite(scores).all() and (scores >= 0).all())
        np.testing.assert_allclose(
            self.search.rmse, np.sqrt(np.mean(scores**2, axis=1)), rtol=1e-12
        )
        for i, subset in self.search.groupby("outer"):
            with self.subTest(outer=i):
                self.assertEqual(subset.key.tolist(), keys)
                self.assertEqual(
                    [f"{s.basis}/{s.loss}/{s.penalty:g}" for s in subset.itertuples()],
                    keys,
                )
                self.assertEqual(self.winners[i], keys[subset.rmse.to_numpy().argmin()])

    def test_inner_membership_and_selected_scores(self):
        ledger = table("folds")
        self.assertFalse(ledger.duplicated(["outer", "repeat", "profile"]).any())
        membership = (
            ledger.groupby(["outer", "repeat", "fold"]).profile.agg(set).to_dict()
        )
        self.assertEqual(len(membership), 16 * 15)
        saved = table("cv").set_index("row", verify_integrity=True)
        self.assertEqual(set(saved.index), set(self.train + 1))
        pools = {i: a for i, (_, _, a, _) in enumerate(self.folds)}
        pools[-1] = self.train
        for i, rows in pools.items():
            with self.subTest(outer=i):
                pred = np.full((3, len(self.y)), np.nan)
                for r, k, a, b in splits(rows, self.profiles):
                    profiles = membership[i, r, k]
                    self.assertEqual(profiles, set(self.profiles[b]))
                    self.assertTrue(profiles.isdisjoint(self.profiles[a]))
                    self.assertTrue(np.isnan(pred[r, b]).all())
                    pred[r, b] = self.refit(i, a, b)
                delta = pred[:, rows] - self.y[rows]
                self.assertTrue(np.isfinite(delta).all())
                chosen = self.search[
                    (self.search.outer == i) & (self.search.key == self.winners[i])
                ].iloc[0]
                self.assertAlmostEqual(
                    chosen.rmse, np.sqrt(np.mean(delta**2)), delta=1e-6
                )
                self.assertAlmostEqual(chosen.mae, np.abs(delta).mean(), delta=1e-6)
                for r in range(3):
                    self.assertAlmostEqual(
                        chosen[f"rmse_{r}"], np.sqrt(np.mean(delta[r] ** 2)), delta=1e-6
                    )
                    if i == -1:
                        np.testing.assert_allclose(
                            saved.loc[rows + 1, f"cv_{r}"], pred[r, rows], atol=1e-6
                        )

    def test_reloaded_model_and_weights(self):
        path = OUT / "count.joblib"
        info = self.selection
        self.assertEqual(info["model_sha256"], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(
            info["config_sha256"],
            sha256((ROOT / "config/counts.json").read_bytes()).hexdigest(),
        )
        model = joblib.load(path)
        fit = model["rate"]
        basis = model["features"]["morphology"].basis
        self.assertEqual(info["selected"], f"{basis}/{fit.loss}/{fit.penalty:g}")
        self.assertEqual(
            (info["basis"], info["loss"], info["penalty"]),
            (basis, fit.loss, fit.penalty),
        )
        self.assertEqual(list(model.feature_names_in_), FIELDS)
        self.assertGreaterEqual(fit.raw_intercept_, CFG["min_intercept"])
        self.assertAlmostEqual(fit.raw_intercept_, info["raw_intercept"])
        self.assertAlmostEqual(fit.intercept_, info["standard_intercept"])
        self.assertAlmostEqual(info["train_mean"], self.y[self.train].mean())
        weights = table("coefficients")
        self.assertTrue((weights[["standard", "beta"]] >= 0).all().all())
        np.testing.assert_array_equal(
            weights.feature, model["features"].get_feature_names_out()
        )
        np.testing.assert_allclose(weights.standard, fit.coef_)
        np.testing.assert_allclose(weights.beta, fit.raw_slopes_)
        d = indicators(self.X.iloc[self.train], basis)
        z = d.loc[:, d.nunique() > 1]
        self.assertEqual(list(z.columns), weights.feature.tolist())
        np.testing.assert_array_equal(z.sum(), weights.support)
        np.testing.assert_allclose(z.mean(), fit.scaler_.mean_)
        np.testing.assert_allclose(z.std(ddof=0), fit.scaler_.scale_)
        np.testing.assert_allclose(
            weights.beta * z.std(ddof=0).to_numpy(), weights.standard
        )
        repeated = self.refit(-1, self.train, np.arange(len(self.X)))
        np.testing.assert_allclose(model.predict(self.X), repeated, atol=1e-6)

    def test_complete_dictionary(self):
        universe = pd.DataFrame(product(*CATEGORIES), columns=FIELDS)
        self.assertEqual(len(universe), 48384)
        for name in CFG["bases"]:
            trans = Morphology(name).fit(self.X.iloc[self.train])
            expected = indicators(universe, name)
            np.testing.assert_array_equal(
                trans.get_feature_names_out(), expected.columns
            )
            np.testing.assert_array_equal(
                trans.transform(universe), expected.to_numpy()
            )
        model = joblib.load(OUT / "count.joblib")
        fit = model["rate"]
        info = self.selection
        weights = table("coefficients")
        features = indicators(universe, info["basis"])[weights.feature].to_numpy()
        direct = info["raw_intercept"] + features @ weights.beta.to_numpy()
        centred = fit.intercept_ + fit.scaler_.transform(features) @ fit.coef_
        pred = model.predict(universe)
        np.testing.assert_allclose(pred, direct, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(pred, centred, atol=1e-12, rtol=1e-12)
        self.assertTrue(
            np.isfinite(pred).all() and np.all(pred >= CFG["min_intercept"])
        )
        np.testing.assert_array_equal(
            pred[universe.zurich == "E"], pred[universe.zurich == "F"]
        )
