"""Check the operating rule, group boundaries and reported results from saved scores."""

import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CFG, FIELDS, NINE, OUT, load_data, operating_point, score


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.groups = load_data()
        cls.splits = pd.read_csv(OUT / "splits.csv")
        cls.threshold = pd.read_csv(OUT / "thresholds.csv", float_precision="round_trip").set_index(
            "method"
        )
        cls.scores = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
        cls.metrics = pd.read_csv(OUT / "metrics.csv").set_index("method")

    def test_partition(self):
        s = self.splits
        self.assertEqual(len(s), 19020)
        np.testing.assert_array_equal(s.row, np.arange(1, len(s) + 1))
        np.testing.assert_array_equal(s.group, self.groups)
        np.testing.assert_array_equal(s.gamma, self.y)
        self.assertEqual(s.groupby("group").partition.nunique().max(), 1)
        self.assertEqual(s.groupby("group").fold.nunique().max(), 1)
        self.assertEqual(set(s.loc[s.partition == "train", "fold"]), set(range(CFG["folds"])))
        self.assertTrue((s.loc[s.partition != "train", "fold"] == -1).all())

    def test_threshold_ties(self):
        y = np.array([0] * 20 + [1] * 4)
        scores = np.array([0.8] + [0.4] * 19 + [0.9, 0.8, 0.8, 0.4])
        self.assertEqual(operating_point(y, scores), (0.8, 0.75, 0.05))
        threshold, recall, fpr = operating_point(y, np.ones_like(y))
        self.assertGreater(threshold, 1)
        self.assertEqual((recall, fpr), (0, 0))

    def test_validation_optimality(self):
        v = pd.read_csv(OUT / "validation_scores.csv", float_precision="round_trip")
        np.testing.assert_array_equal(
            v.row, self.splits.loc[self.splits.partition == "validation", "row"]
        )
        for method, row in self.threshold.iterrows():
            cut, rec, fpr = operating_point(v.gamma, v[method])
            self.assertEqual(row.threshold, cut)
            np.testing.assert_allclose([row.val_recall, row.val_fpr], [rec, fpr], atol=1e-14)
            self.assertLessEqual(fpr, CFG["background_limit"])

    def test_test_metrics(self):
        p = self.scores
        np.testing.assert_array_equal(
            p.row, self.splits.loc[self.splits.partition == "test", "row"]
        )
        np.testing.assert_array_equal(p.gamma, self.y[p.row.to_numpy() - 1])
        for method, r in self.metrics.iterrows():
            pred = p[method] >= self.threshold.loc[method, "threshold"]
            pos = p.gamma.eq(1)
            tp, fp, fn, tn = (
                (pred & pos).sum(),
                (pred & ~pos).sum(),
                (~pred & pos).sum(),
                (~pred & ~pos).sum(),
            )
            self.assertEqual((tp, fp, fn, tn), (r.tp, r.fp, r.fn, r.tn))
            pr, rc, _ = precision_recall_curve(p.gamma, p[method])
            np.testing.assert_allclose(
                [
                    r.accuracy,
                    r.balanced_accuracy,
                    r.precision,
                    r.recall,
                    r.f1,
                    r.fpr,
                    r.roc_auc,
                    r.pr_auc,
                ],
                [
                    (tp + tn) / len(pos),
                    (tp / (tp + fn) + tn / (tn + fp)) / 2,
                    tp / max(1, tp + fp),
                    tp / (tp + fn),
                    2 * tp / (2 * tp + fn + fp),
                    fp / (tn + fp),
                    roc_auc_score(pos, p[method]),
                    auc(rc, pr),
                ],
                atol=1e-12,
            )

    def test_fitted_models(self):
        rows = self.scores.iloc[::29]
        X = self.X.iloc[rows.row.to_numpy() - 1]
        models = joblib.load(OUT / "models.joblib")
        self.assertEqual(set(models), set(CFG["grids"]) | {"Nine"})
        for name, model in models.items():
            features = NINE if name == "Nine" else FIELDS
            self.assertEqual(list(model.feature_names_in_), features)
            np.testing.assert_allclose(score(model, X[features]), rows[name], atol=1e-12)
        np.testing.assert_allclose(-X.fAlpha, rows.Angle)

    def test_selection_and_diagnostics(self):
        s = json.loads((OUT / "selection.json").read_text())
        cv = pd.read_csv(OUT / "search.csv")
        best = cv[cv.selected].groupby("method").test_recall5.mean()
        self.assertEqual(best[list(CFG["grids"])].idxmax(), s["winner"])
        for name, v in s["mean_cv"].items():
            self.assertAlmostEqual(best[name], v)
        stages = pd.read_csv(OUT / "stages.csv")
        self.assertEqual(len(stages), 2 * 180 * CFG["folds"])
        self.assertEqual(
            pd.read_csv(OUT / "importance.csv").shape, (CFG["permutation_repeats"], 11)
        )
        regime = pd.read_csv(OUT / "regimes.csv")
        for _, block in regime.groupby("feature"):
            self.assertEqual(block.fp.sum(), self.metrics.loc[s["winner"], "fp"])
            self.assertEqual(block.fn.sum(), self.metrics.loc[s["winner"], "fn"])
