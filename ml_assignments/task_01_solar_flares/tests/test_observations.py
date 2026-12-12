"""Independent checks for the 1978 descriptive statistics."""

import unittest

import numpy as np
import pandas as pd

from data import partitions, read_data
from observations import class_spread, hypotheses, profile_noise, quality, responses


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_data()
        profiles, train, test, transfer = partitions(cls.data)
        frame = responses(cls.data, profiles)
        cls.parts = {
            "train": frame.iloc[train],
            "test": frame.iloc[test],
            "transfer": frame.iloc[transfer],
        }

    def test_quality(self):
        checks = quality(self.data).set_index("check")
        for label, n in {
            "records": 1066,
            "distinct_records": 365,
            "profiles": 244,
            "conflicting_profiles": 74,
            "C_zero_with_M_or_X": 19,
        }.items():
            self.assertEqual(checks.at[label, "count"], n)
        freq = checks.dropna(subset=["documented"])
        self.assertEqual(len(freq), 27)
        mismatch = freq[freq["count"] != freq.documented]
        self.assertEqual(list(mismatch.index), ["M_equals_5", "M_equals_6"])
        self.assertEqual(mismatch.at["M_equals_5", "first_row"], 972)

    def test_class_variation(self):
        train = self.parts["train"]
        stats = class_spread(train).set_index("zurich")
        self.assertEqual(set(stats.index), set("BCDEH"))
        self.assertEqual(stats.n.sum(), 796)
        self.assertEqual(stats.active.sum(), 129)
        self.assertEqual(stats.multiple.sum(), 47)
        np.testing.assert_allclose(stats["mean"], stats.occurrence + stats.excess)
        for label in stats.index:
            y = train.C[train.zurich == label].to_numpy()
            self.assertAlmostEqual(stats.at[label, "variance"], y.var(ddof=1))

    def test_profile_bounds(self):
        for split, frame in self.parts.items():
            table = profile_noise(frame, split).set_index("component")
            for name, row in table.iterrows():
                y = frame[name].to_numpy()
                within = sum(((v - v.mean()) ** 2).sum() for _, v in frame.groupby("profile")[name])
                self.assertAlmostEqual(row.within_sse, within)
                self.assertAlmostEqual(row.min_rmse, np.sqrt(within / len(y)))
                self.assertAlmostEqual(row.max_r2, 1 - within / (len(y) * y.var()))
                self.assertAlmostEqual(row.between_sse + within, row.total_sse)
                self.assertAlmostEqual(row.pooled_variance, within / (len(y) - row.profiles))

    def test_profile_example(self):
        data = pd.DataFrame({"C": [0, 0, 6, 1]})
        frame = responses(data, ["a", "a", "a", "b"])
        stats = profile_noise(frame, "example").set_index("component")
        for key, sse in {"count": 24, "occurrence": 2 / 3, "excess": 50 / 3}.items():
            self.assertAlmostEqual(stats.at[key, "within_sse"], sse)
            self.assertEqual(stats.at[key, "conflicting"], 1)
        self.assertEqual(stats.at["count", "weighted_mean"], 2)

    def test_contrasts_by_resampling_rows_of_whole_profiles(self):
        train = self.parts["train"]
        table = hypotheses(train).set_index(["hypothesis", "component"])
        members = list(train.groupby("profile", sort=True).indices.values())
        rng = np.random.default_rng(251)
        draws = rng.integers(len(members), size=(2000, len(members)))
        y = train.C.to_numpy()
        targets = np.column_stack((y, y > 0, np.maximum(y - 1, 0)))
        masks = {"H1": train.zurich.isin(["D", "E"]), "H2": train.previous != "1"}
        for label, mask in masks.items():
            group = mask.to_numpy()
            actual = table.loc[label].loc[["count", "occurrence", "excess"]]
            np.testing.assert_array_equal(actual.n1, group.sum())
            np.testing.assert_array_equal(actual.n0, (~group).sum())
            np.testing.assert_allclose(actual.mean1, targets[group].mean(axis=0))
            np.testing.assert_allclose(actual.mean0, targets[~group].mean(axis=0))
            np.testing.assert_allclose(actual.difference, actual.mean1 - actual.mean0)
            deltas = []
            for draw in draws:
                # Expand the sample into individual rows independently of the
                # sums used by the production implementation.
                idx = np.concatenate([members[j] for j in draw])
                left, right = idx[group[idx]], idx[~group[idx]]
                deltas.append(targets[left].mean(axis=0) - targets[right].mean(axis=0))
            bounds = np.percentile(deltas, [2.5, 97.5], axis=0)
            np.testing.assert_allclose(actual[["low", "high"]], bounds.T)


if __name__ == "__main__":
    unittest.main()
