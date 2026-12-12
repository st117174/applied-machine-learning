"""Reproduce the variance-weighted comparisons from training profiles alone."""

import json
import unittest
from hashlib import sha256
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from components import PLAN, indicators, matrix, normal_equations, terms
from data import CATEGORIES, FIELDS, OUT, ROOT, partitions, read_data
from weighted import blocks, fit_weighted, weights


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


def splits(profiles):
    for r, seed in enumerate(PLAN["seeds"]):
        cv = GroupKFold(5, shuffle=seed is not None, random_state=seed)
        for k, (a, b) in enumerate(cv.split(profiles, groups=profiles)):
            yield r, k, a, b


class WeightedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = read_data()
        groups, train, _, _ = partitions(data)
        cls.x = data.iloc[train][FIELDS]
        cls.y = data.C.iloc[train].to_numpy(dtype=float)
        cls.rows = train + 1
        cls.groups = groups[train]
        cls.record = json.loads((OUT / "weighted_fit.json").read_text())
        cls.grid = table("weighted_search")
        cls.outer = table("weighted_outer")

    def test_variances_and_weighted_products(self):
        # Include a singleton and a class with no variation.
        x = pd.DataFrame({"zurich": list("BBBCDEED")})
        y = np.array([0.0, 0.0, 0.0, 8.0, 1.0, 0.0, 3.0, 1.0])
        local = []
        for key in x.zurich:
            group = y[x.zurich == key]
            sse = np.sum((group[:, None] - group) ** 2) / (2 * len(group))
            local.append((sse + 15 * y.var(ddof=1)) / (len(group) + 14))
        expected = np.array([np.ones(len(y)), 1 / np.sqrt(local), 1 / np.array(local)])
        expected /= expected.mean(1, keepdims=True)
        np.testing.assert_allclose(weights(x, y), expected)
        np.testing.assert_array_equal(weights(x, np.ones_like(y)), np.ones_like(expected))
        design = np.column_stack([np.ones(len(y)), x.zurich == "E", x.zurich == "C"])
        for w in expected:
            gram, rhs, scale = normal_equations(design, y[:, None], w)
            scaled = np.sqrt(w[:, None]) * design
            np.testing.assert_allclose(gram, scaled.T @ scaled / len(y))
            np.testing.assert_allclose(rhs.ravel(), scaled.T @ (np.sqrt(w) * y) / len(y))
            np.testing.assert_allclose(scale[1:], design[:, 1:].std(0))

    def selected(self, outer):
        grid = self.grid[self.grid.outer == outer]
        self.assertEqual(grid.power.tolist(), [0.0, 0.5, 1.0])
        return [grid.loc[grid[col].idxmin()].to_dict() for col in ("rmse", "direct_rmse")]

    def test_selection_and_integrity(self):
        for name, digest in self.record["hashes"].items():
            self.assertEqual(sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(set(self.grid.outer), set(range(-1, 15)))
        zero = self.grid[self.grid.power == 0].set_index("outer").sort_index()
        original = table("choices").set_index("outer").sort_index()
        np.testing.assert_array_equal(zero["first"], original.occurrence)
        np.testing.assert_array_equal(zero.extra, original.excess)
        np.testing.assert_allclose(zero.rmse, original.rmse, rtol=1e-10)
        self.assertTrue((zero.direct_rmse <= original.direct_rmse + 1e-12).all())
        self.assertEqual(self.selected(-1), self.record["selected"])
        scores = {}
        for name in ("original", "weighted", "direct"):
            error = self.outer[name] - self.outer.y
            scores[name] = np.linalg.norm(error) / np.sqrt(len(error))
            self.assertAlmostEqual(scores[name], self.record["outer_rmse"][name])
        self.assertEqual(min(scores, key=scores.get), self.record["procedure"])

    def test_blocks_and_refits(self):
        self.assertEqual(len(self.outer), 3 * len(self.rows))
        self.assertFalse(self.outer.duplicated(["repeat", "row"]).any())
        original = table("outer").set_index(["outer", "row"]).prediction
        ledger = table("folds").groupby(["outer", "repeat", "fold"]).row.agg(set)
        for i, (r, k, a, b) in enumerate(splits(self.groups)):
            with self.subTest(outer=i):
                self.assertTrue(set(self.groups[a]).isdisjoint(self.groups[b]))
                frame = self.outer[self.outer.outer == i].sort_values("row")
                self.assertTrue((frame["repeat"].eq(r) & frame.fold.eq(k)).all())
                np.testing.assert_array_equal(frame.row, self.rows[b])
                np.testing.assert_array_equal(frame.y, self.y[b])
                np.testing.assert_allclose(frame.original, original.loc[i].loc[frame.row])
                model = fit_weighted(self.x.iloc[a], self.y[a], self.selected(i))
                p = model.components(self.x.iloc[b])
                np.testing.assert_allclose(frame[["occurrence", "excess", "direct"]], p, atol=1e-10)
                np.testing.assert_allclose(frame.weighted, p[:, :2].sum(1), atol=1e-10)
                self.check_inner(i, a, ledger)
        self.check_inner(-1, np.arange(len(self.rows)), ledger)

    def check_inner(self, outer, rows, ledger):
        groups = self.groups[rows]
        for r, k, a, b in blocks(groups):
            self.assertTrue(set(groups[a]).isdisjoint(groups[b]))
            self.assertEqual(set(self.rows[rows[b]]), ledger.loc[outer, r, k])

    def test_weighted_optimality(self):
        fit = joblib.load(OUT / "weighted.joblib")
        features = indicators(self.x, fit.encoder)
        first = (self.y > 0).astype(float)
        pair, direct = self.selected(-1)
        for key, target in (("occurrence", first), ("excess", self.y - first), ("count", self.y)):
            part = fit.models[key]
            power = (direct if key == "count" else pair)["power"]
            w = weights(self.x, self.y)[[0, 0.5, 1].index(power)]
            x = matrix(terms(features, part.design), part.names, len(self.y))
            beta = part.coef
            grad = x.T @ (w * (x @ beta - target)) / len(self.y)
            grad += part.penalty * x.var(0) * beta
            # Only the probability fit can have a nonzero sum-constraint multiplier.
            if key == "occurrence" and beta.sum() >= 1 - 1e-10:
                grad += max(0, -grad.min())
            np.testing.assert_allclose(np.minimum(beta, grad), 0, atol=1e-8)

    def test_predictions_on_all_codes(self):
        x = pd.DataFrame(product(*CATEGORIES), columns=FIELDS)
        self.assertEqual(len(x), 48384)
        base = joblib.load(OUT / "model.joblib")
        fit = joblib.load(OUT / "weighted.joblib")
        rebuilt = fit_weighted(self.x, self.y, self.selected(-1))
        for key, part in fit.models.items():
            self.assertTrue(np.all(part.coef >= 0))
            self.assertEqual(part.names, rebuilt.models[key].names)
            np.testing.assert_allclose(part.coef, rebuilt.models[key].coef, atol=1e-10)
        for model in (base, fit):
            self.assertLessEqual(model.models["occurrence"].coef.sum(), 1 + 1e-10)
            p = np.vstack([model.components(x.iloc[i : i + 4096]) for i in range(0, len(x), 4096)])
            self.assertTrue(np.isfinite(p).all() and (p >= 0).all())
            self.assertTrue((p[:, 0] <= 1 + 1e-10).all())
            np.testing.assert_array_equal(p[x.zurich == "E"], p[x.zurich == "F"])


if __name__ == "__main__":
    unittest.main()
