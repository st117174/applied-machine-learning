"""Scientific and reproducibility checks on the saved complete experiment."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd

from data import C, FIELDS, OUT, folds, partitions, read_data
from models import design, inverse, forward


class TestFlareStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_data()
        cls.groups, cls.train, cls.test, cls.transfer = partitions(cls.data)

    def test_partitions_are_disjoint_and_complete(self):
        parts = [self.train, self.test, self.transfer]
        self.assertEqual(len(set(np.concatenate(parts))), len(self.data))
        for i, a in enumerate(parts):
            for b in parts[i+1:]:
                self.assertTrue(set(self.groups[a]).isdisjoint(self.groups[b]))
        self.assertEqual(set(self.data.iloc[self.transfer].zurich), {"F"})
        self.assertNotIn("F", self.data.iloc[self.train].zurich.values)

    def test_group_cv_and_nested_splits(self):
        nested = pd.read_csv(OUT / "nested_splits.csv")
        for k, (a, b) in enumerate(folds(self.train, self.groups)):
            self.assertTrue(set(self.groups[a]).isdisjoint(self.groups[b]))
            subset = nested[nested.outer == k]
            self.assertEqual(set(subset.row-1), set(a))
            self.assertEqual(len(subset), len(a))
            self.assertEqual(subset.assign(profile=self.groups[subset.row-1]).groupby("profile").inner.nunique().max(), 1)

    def test_model_inputs_exclude_future_outputs(self):
        model = joblib.load(OUT / "model.joblib")
        self.assertEqual(list(model.feature_names_in_) if hasattr(model, "feature_names_in_")
                         else list(model["basis"]["indicators"].encoder_.feature_names_in_), FIELDS)
        names = model["basis"].get_feature_names_out()
        self.assertNotIn("zurich_F", names)
        self.assertNotIn("spot_area_2", names)

    def test_inverse_transforms(self):
        for name in ("raw","sqrt","log"):
            np.testing.assert_allclose(inverse(forward(np.array([0,1,3,8]),name),name),[0,1,3,8])
        self.assertEqual(inverse(np.array([-1.0]),"sqrt")[0],0.0)

    def test_final_predictions_and_metrics(self):
        model = joblib.load(OUT / "model.joblib")
        selection = json.loads((OUT/"selection.json").read_text())
        results = pd.read_csv(OUT/"metrics.csv")
        label = next(k for k,v in selection["finalists"].items() if v==selection["winner"])
        pred = pd.read_csv(OUT/"predictions.csv")
        for split in ("train","cv","test","transfer"):
            p = pred[(pred.model==label)&(pred.split==split)]
            rows = p.row.to_numpy()-1
            np.testing.assert_array_equal(p.y, self.data.C.iloc[rows])
            if split!="cv":
                np.testing.assert_allclose(model.predict(self.data[FIELDS].iloc[rows]),p.prediction,atol=1e-10)
            measured = np.sqrt(np.mean((p.y-p.prediction)**2))
            self.assertAlmostEqual(measured,results[(results.model==label)&(results.split==split)].rmse.iloc[0])

    def test_candidate_choice(self):
        grid = pd.read_csv(OUT/"search.csv")
        winner = json.loads((OUT/"selection.json").read_text())["winner"]
        self.assertEqual(grid.loc[grid[grid.target=="raw"].rmse.idxmin(),"key"],winner)
