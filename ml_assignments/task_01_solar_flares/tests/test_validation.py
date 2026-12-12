"""Audit the full-sample validation against the original 1978 observations."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from data import FIELDS, OUT, read_data
from validation_models import poisson


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", float_precision="round_trip")


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = read_data()
        cls.y = data.C.to_numpy(float)
        cls.g = data[FIELDS].agg("|".join, axis=1).to_numpy()
        cls.means = data.C.groupby(cls.g).transform("mean").to_numpy()
        cls.pred = table("validation_predictions").assign(zero=0.0)
        cls.metrics = table("validation_metrics").set_index("model")

    def test_conflicting_profiles_and_empirical_bound(self):
        counts = table("profile_counts").set_index("profile")
        grouped = pd.Series(self.y).groupby(self.g)
        pd.testing.assert_frame_equal(
            counts[["size", "nunique", "min", "max", "mean"]],
            grouped.agg(["size", "nunique", "min", "max", "mean"]),
            check_names=False,
            check_dtype=False,
        )
        # Pairwise differences yield the within-profile sum of squares without means.
        sse = grouped.apply(
            lambda a: np.sum(np.subtract.outer(a.values, a.values) ** 2) / (2 * len(a))
        )
        np.testing.assert_allclose(counts.within_sse, sse)
        rows = np.flatnonzero(self.g == "E|S|O|1|3|1|1|2|1|1")
        np.testing.assert_array_equal(rows + 1, [142, 151, 649])
        np.testing.assert_array_equal(self.y[rows], [0, 0, 6])
        mixed = counts["nunique"] > 1
        self.assertEqual(
            (len(counts), mixed.sum(), counts.loc[mixed, "size"].sum()), (244, 74, 709)
        )
        full = table("profile_noise").set_index(["split", "component"]).loc[("full", "count")]
        self.assertEqual((full.conflicting, full.conflicting_rows), (74, 709))
        self.assertAlmostEqual(full.within_sse, sse.sum())
        self.assertAlmostEqual(full.min_rmse, root_mean_squared_error(self.y, self.means))
        self.assertAlmostEqual(full.max_r2, r2_score(self.y, self.means))

    def test_outer_folds_and_training_means(self):
        self.assertEqual(len(self.pred), 5 * len(self.y))
        for repeat in range(5):
            run = self.pred.loc[self.pred["repeat"] == repeat].sort_values("row")
            np.testing.assert_array_equal(run.row, np.arange(1, len(self.y) + 1))
            np.testing.assert_array_equal(run.y, self.y)
            cv = GroupKFold(5, shuffle=True, random_state=20261212 + repeat)
            for k, (train, test) in enumerate(cv.split(self.g, groups=self.g)):
                np.testing.assert_array_equal(np.flatnonzero(run.fold == k), test)
                self.assertTrue(set(self.g[train]).isdisjoint(self.g[test]))
                np.testing.assert_allclose(run.iloc[test]["mean"], self.y[train].mean())
            values = run[self.metrics.index]
            self.assertTrue(np.isfinite(values).all().all() and (values >= 0).all().all())
            part = values.groupby(self.g)
            np.testing.assert_allclose(part.max(), part.min(), atol=1e-12, rtol=0)

    def test_inner_minima_and_predictions(self):
        grid = table("validation_search")
        self.assertEqual(len(grid), 25 * (48 + 13 + 3 * 7))
        models = ["morphology", "partial_pooling", "poisson_identity"]
        for (r, k), block in self.pred.groupby(["repeat", "fold"]):
            curves = grid.loc[(grid["repeat"] == r) & (grid.fold == k)]
            best = curves.loc[curves.groupby("model").rmse.idxmin()].set_index("model")
            for key in ["first", "extra"]:
                self.assertTrue(block[key].eq(best.loc["sum_model", key]).all())
            self.assertTrue(block.alpha.eq(best.loc["positive", "penalty"]).all())
            for name in models:
                self.assertTrue(block[name + "_penalty"].eq(best.loc[name, "penalty"]).all())
            winner = best.loc[models, "rmse"].idxmin()
            self.assertTrue(block.selected_family.eq(winner).all())
            np.testing.assert_array_equal(block.selected_extension, block[winner])
            np.testing.assert_allclose(block.average_old, (block.sum_model + block.positive) / 2)

    def test_error_decomposition_and_scores(self):
        y = self.pred.y.to_numpy()
        means = self.means[self.pred.row.to_numpy() - 1]
        within = np.mean((y - means) ** 2)
        runs = table("validation_repeats").set_index(["model", "repeat"])
        for name, row in self.metrics.iterrows():
            values = self.pred[name].to_numpy()
            self.assertAlmostEqual(row.rmse, root_mean_squared_error(y, values))
            self.assertAlmostEqual(row.r2, r2_score(y, values))
            self.assertAlmostEqual(row.mae, mean_absolute_error(y, values))
            for mask, score in [
                (y == 0, row.mae_zero),
                (y > 0, row.mae_active),
                (y >= 2, row.mae_multiple),
            ]:
                self.assertAlmostEqual(score, mean_absolute_error(y[mask], values[mask]))
            self.assertAlmostEqual(row.within_mse, within)
            self.assertAlmostEqual(row.profile_mse, np.mean((means - values) ** 2))
            self.assertAlmostEqual(row.rmse**2, within + row.profile_mse)
            self.assertAlmostEqual(row.within_share, within / row.rmse**2)
            for r, part in self.pred.groupby("repeat"):
                self.assertAlmostEqual(
                    runs.loc[(name, r), "rmse"], root_mean_squared_error(part.y, part[name])
                )

    def test_paired_profile_intervals(self):
        # Represent a bootstrap sample by multiplicities, shared across all models.
        ids, counts = np.unique(self.g, return_counts=True)
        draws = np.random.default_rng(117174).integers(len(ids), size=(10000, len(ids)))
        weight = np.array([np.bincount(sample, minlength=len(ids)) for sample in draws], float)
        weight /= (5 * (weight @ counts))[:, None]
        errors = self.pred[self.metrics.index].sub(self.pred.y, axis=0)
        profiles = self.g[self.pred.row.to_numpy() - 1]
        estimates = {
            "rmse": np.sqrt(weight @ (errors**2).groupby(profiles).sum().to_numpy()),
            "mae": weight @ errors.abs().groupby(profiles).sum().to_numpy(),
        }
        baseline = self.metrics.index.get_loc("positive")
        for score, values in estimates.items():
            differences = values - values[:, [baseline]]
            expected = np.percentile(differences, [2.5, 97.5], axis=0).T
            np.testing.assert_allclose(
                self.metrics[[score + "_low", score + "_high"]], expected, atol=1e-12
            )

    def test_poisson_identity_on_two_groups(self):
        # Without a penalty the two fitted means match the group means if ordered.
        x = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1]])
        for y, expected in [([0, 1, 2, 2, 3, 4], [1.0, 2.0]), ([2, 3, 4, 0, 1, 2], [2.0, 0.0])]:
            fit = poisson(x, np.asarray(y, float), 0.0, np.array([0.5, 0.5]))
            np.testing.assert_allclose(fit, expected, atol=1e-5)
