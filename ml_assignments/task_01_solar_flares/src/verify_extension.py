"""Independent checks for the profile-level refinement."""

import json

import joblib
import numpy as np
import pandas as pd
from data import FIELDS, OUT, folds, partitions, read_data
from experiment import metrics

df = read_data()
g, tr, te, tf = partitions(df)
m = joblib.load(OUT / "refined.joblib")
grid = pd.read_csv(OUT / "refinement_grid.csv")
d = json.loads((OUT / "refinement.json").read_text())
assert len(grid) == 900 and d["preferred"] == "expanded"
for k, (a, b) in enumerate(folds(tr, g)):
    assert not set(g[a]) & set(g[b])
    for u, v in folds(a, g):
        assert not set(g[u]) & set(g[v])
    assert np.isclose(d["inner"][k]["rmse"], grid[grid.outer == k].rmse.min())
assert np.isclose(d["best"]["rmse"], grid[grid.outer == -1].rmse.min())
p = pd.read_csv(OUT / "refinement_predictions.csv")
q = pd.read_csv(OUT / "refinement_metrics.csv")
for split, ids in [("nested", tr), ("train", tr), ("test", te), ("transfer", tf)]:
    for kind in ["expanded", "previous"]:
        rows = p[(p.split == split) & (p.method == kind)]
        np.testing.assert_array_equal(rows.row, ids + 1)
        np.testing.assert_array_equal(rows.y, df.C.to_numpy()[ids])
        if split != "nested" and kind == "expanded":
            np.testing.assert_allclose(rows.prediction, m.predict(df[FIELDS].iloc[ids]), atol=1e-10)
        for key, value in metrics(rows.y, rows.prediction).items():
            assert np.isclose(q.loc[(q.split == split) & (q.method == kind), key].item(), value)
assert len(pd.read_csv(OUT / "refinement_bootstrap.csv")) == 600
print("Group separation, search, predictions and scores verified.")
