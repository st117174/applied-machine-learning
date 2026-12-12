"""Numerical checks of the constrained fits and their categorical prediction domain."""

import unittest
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from components import GRID, normal_equations, refit, responses, solve
from data import CATEGORIES, FIELDS, OUT, REFERENCE, partitions, read_data


def binary_features(x):
    """Construct the indicators directly from the documented codes."""
    groups = {
        "zurich": {"bipolar_penumbra": "CDEF", "both": "DEF", "wide": "EF"},
        "activity": {"steady": "2"},
        "previous": {"prior": "23", "strong_prior": "3"},
        "evolution": {"growth": "3"},
        "largest": {"mature": "SAHK", "large": "HK", "asymmetric": "AK", "large_asymmetric": "K"},
        "distribution": {"interior": "IC", "compact": "C"},
        "historical": {"historical": "1"},
        "this_pass": {"pass": "1"},
        "area": {"area": "2"},
        "spot_area": {"spot_area": "2"},
    }
    return {
        key: x[field].isin(list(levels)).to_numpy()
        for field, labels in groups.items()
        for key, levels in labels.items()
    }


class ComponentTests(unittest.TestCase):
    def test_direct_constrained_minimum(self):
        x = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]] * 2, dtype=float)
        y = np.array([0, 2, 4, 0, 1, 3])
        targets = responses(y)
        np.testing.assert_array_equal(targets[:, 0], np.minimum(y, 1))
        np.testing.assert_array_equal(targets[:, :2].sum(axis=1), y)
        np.testing.assert_array_equal(targets[:, 2], y)
        # No joint activations in training. The probability bound is active at low penalty.
        for penalty in (0.03, 3):
            coef = solve(*normal_equations(x, targets), penalty, [True, False, False])
            for j, t in enumerate(targets.T):

                def risk(b):
                    return np.mean((x @ b - t) ** 2) + penalty * np.sum(x.var(0) * b**2)

                constraints = [{"type": "ineq", "fun": lambda b: 1 - b.sum()}] if j == 0 else []
                fit = minimize(
                    risk,
                    np.zeros(3),
                    method="SLSQP",
                    bounds=[(0, None)] * 3,
                    constraints=constraints,
                    tol=1e-13,
                )
                self.assertTrue(fit.success, fit.message)
                np.testing.assert_allclose(coef[:, j], fit.x, atol=1e-6)
            if penalty < 1:
                self.assertAlmostEqual(coef[:, 0].sum(), 1)
            else:
                self.assertLess(coef[:, 0].sum(), 1)

    def test_constant_inputs(self):
        x = pd.DataFrame([REFERENCE] * 4, columns=FIELDS)
        for y in (np.zeros(4), np.ones(4), np.array([2, 4, 1, 5])):
            fit = refit(x, y, [0, 0, 0])
            self.assertTrue(all(not part.names for part in fit.models.values()))
            np.testing.assert_allclose(fit.predict(x), y.mean())
            np.testing.assert_allclose(fit.components(x)[:, 0], (y > 0).mean())

    def check_domain(self, fit):
        x = pd.DataFrame(product(*CATEGORIES), columns=FIELDS)
        self.assertEqual(len(x), 48384)
        features = binary_features(x)
        expected = np.empty((len(x), 3))
        for j, name in enumerate(("occurrence", "excess", "count")):
            part = fit.models[name]
            self.assertTrue(np.all(part.coef >= 0))
            expected[:, j] = part.coef[0]
            for key, value in zip(part.names, part.coef[1:], strict=True):
                bits = [features[k] for k in key.split("__")]
                expected[:, j] += value * np.logical_and.reduce(bits)
        self.assertTrue(np.isfinite(expected).all())
        self.assertLessEqual(fit.models["occurrence"].coef.sum(), 1 + 1e-10)
        self.assertLessEqual(expected[:, 0].max(), 1 + 1e-10)
        actual = fit.components(x)
        np.testing.assert_array_equal(actual[x.zurich == "E"], actual[x.zurich == "F"])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(fit.predict(x), expected[:, :2].sum(1), atol=1e-12, rtol=1e-12)

    def test_training_fit(self):
        data = read_data()
        train = data.iloc[partitions(data)[1]]
        self.assertEqual(len(train), 796)
        settings = [GRID.index((design, 0.1)) for design in ("pairs", "cross", "activity")]
        self.check_domain(refit(train[FIELDS], train.C.to_numpy(), settings))

    @unittest.skipUnless((OUT / "model.joblib").exists(), "No exported model")
    def test_exported_fit(self):
        self.check_domain(joblib.load(OUT / "model.joblib"))


if __name__ == "__main__":
    unittest.main()
