"""Verify the linear comparisons using only responses in the fitting sample."""

import unittest

import numpy as np
import pandas as pd

from controls import interactions, inverse, pipeline, run
from data import CATEGORIES, FIELDS, REFERENCE, folds, partitions, read_data

MODELS = {"mean", "ols", "physical", "pairs", "ridge", "lasso", "enet", "raw", "sqrt", "log"}


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = read_data()
        groups, train, test, transfer = partitions(data)
        data.loc[np.r_[test, transfer], "C"] = np.nan
        cls.scores, cls.search, cls.predictions = run(data, train_only=True)
        cls.train = train
        cls.data = data
        cls.blocks = folds(train, groups)
        cls.codes = np.column_stack(
            [
                data[field] == code
                for field, categories, ref in zip(FIELDS, CATEGORIES, REFERENCE)
                for code in categories
                if code != ref
            ]
        ).astype(float)

    def test_interactions_and_inverse(self):
        example = pd.DataFrame(
            {
                "zurich": list("CDEFH"),
                "largest": list("AKRSH"),
                "evolution": list("33133"),
                "previous": list("31232"),
                "activity": list("21222"),
            }
        )
        np.testing.assert_array_equal(
            interactions(example), [[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]]
        )
        z = np.array([-2.0, 0, 3.0])
        np.testing.assert_array_equal(inverse("sqrt", z), [0, 0, 9])
        np.testing.assert_allclose(1 + inverse("log", z), np.exp(z))

    def test_pair_design_is_fitted_per_fold(self):
        i, j = np.triu_indices(self.codes.shape[1], k=1)
        design = np.column_stack([self.codes, self.codes[:, i] * self.codes[:, j]])
        for a, b in self.blocks:
            pipe = pipeline("ridge", "pairs", 1)[:-1].fit(self.data.iloc[a][FIELDS])
            keep = np.ptp(design[a], axis=0) > 0
            x = design[a][:, keep]
            expected = (design[b][:, keep] - x.mean(0)) / x.std(0)
            np.testing.assert_allclose(
                pipe.transform(self.data.iloc[b][FIELDS]), expected, atol=1e-12
            )

    def test_scores_and_grid(self):
        self.assertEqual(len(self.search), 45)
        self.assertEqual(set(self.scores.model), MODELS)
        self.assertEqual(set(self.scores.split), {"train", "cv"})
        self.assertEqual(len(self.predictions), 2 * len(MODELS) * len(self.train))
        for name in sorted(MODELS):
            search = self.search[self.search.model == name]
            winner = search.loc[search.rmse.idxmin()]
            for split in ("train", "cv"):
                with self.subTest(model=name, split=split):
                    score = self.scores.set_index(["model", "split"]).loc[name, split]
                    pred = self.predictions
                    p = pred[(pred.model == name) & (pred.split == split)]
                    self.assertEqual((score.basis, score.alpha), (winner.basis, winner.alpha))
                    self.assertEqual(score.n, len(self.train))
                    np.testing.assert_array_equal(p.row, self.train + 1)
                    np.testing.assert_array_equal(p.y, self.data.C.iloc[self.train])
                    error = p.prediction - p.y
                    expected = [
                        abs(error).mean(),
                        np.linalg.norm(error) / np.sqrt(len(p)),
                        1 - error.dot(error) / ((p.y - p.y.mean()) ** 2).sum(),
                        (p.prediction < 0).mean(),
                        error.mean(),
                    ]
                    actual = [score.mae, score.rmse, score.r2, score.negative, score.bias]
                    np.testing.assert_allclose(actual, expected, atol=1e-12)
                    if split == "cv":
                        self.assertAlmostEqual(score.rmse, winner.rmse)

    def test_least_squares_and_sparse_penalties(self):
        x = self.data.iloc[self.train][FIELDS]
        y = self.data.C.to_numpy()[self.train]
        for name, l1_ratio in (
            ("ols", 0),
            ("physical", 0),
            ("pairs", 0),
            ("lasso", 1),
            ("enet", 0.5),
        ):
            spec = self.scores[self.scores.model == name].iloc[0]
            fit = pipeline(name, spec.basis, spec.alpha).fit(x, y)
            beta = fit[-1].coef_
            error = fit.predict(x) - y
            self.assertAlmostEqual(error.mean(), 0)
            grad = fit[:-1].transform(x).T @ error / len(y)
            grad += spec.alpha * (1 - l1_ratio) * beta
            # At zero the L1 subgradient spans an interval, elsewhere it has a fixed sign.
            threshold = spec.alpha * l1_ratio
            active = beta != 0
            self.assertTrue(np.all(abs(grad[~active]) <= threshold + 1e-7))
            np.testing.assert_allclose(grad[active], -threshold * np.sign(beta[active]), atol=1e-7)

    def test_transformed_ridge_by_normal_equations(self):
        y = self.data.C.to_numpy()
        for name, forward, back in [
            ("raw", np.asarray, np.asarray),
            ("sqrt", np.sqrt, lambda z: np.clip(z, 0, None) ** 2),
            ("log", np.log1p, np.expm1),
        ]:
            pred = self.predictions
            cv = pred[(pred.model == name) & (pred.split == "cv")].set_index("row")
            alpha = self.scores[self.scores.model == name].alpha.iloc[0]
            for spec in self.search[self.search.model == name].itertuples():
                errors, validation = [], []
                for a, b in self.blocks:
                    codes = self.codes
                    keep = np.ptp(codes[a], axis=0) > 0
                    sample = codes[a][:, keep]
                    x = (sample - sample.mean(0)) / sample.std(0)
                    v = (codes[b][:, keep] - sample.mean(0)) / sample.std(0)
                    t = forward(y[a])
                    beta = np.linalg.solve(
                        x.T @ x + spec.alpha * np.eye(x.shape[1]), x.T @ (t - t.mean())
                    )
                    z = t.mean() + v @ beta
                    errors.extend(back(t.mean() + x @ beta) - y[a])
                    validation.extend(back(z) - y[b])
                    if spec.alpha == alpha:
                        np.testing.assert_allclose(cv.loc[b + 1, "z"], z, atol=1e-10)
                        np.testing.assert_allclose(cv.loc[b + 1, "prediction"], back(z), atol=1e-10)
                self.assertAlmostEqual(spec.rmse, np.sqrt(np.mean(np.square(validation))))
                self.assertAlmostEqual(spec.train_rmse, np.sqrt(np.mean(np.square(errors))))


if __name__ == "__main__":
    unittest.main()
