"""Recompute the grouped validation operating points from saved weights."""

import joblib
import numpy as np
import pandas as pd
from common import FIELDS, NINE, OUT, load_data, operating_point, partition
from evaluate import evaluate

X, y, g = load_data()
tr, va, te, _ = partition(X, y, g)
model = joblib.load(OUT / "geometry.joblib")
pred = pd.read_csv(OUT / "geometry_validation.csv", float_precision="round_trip")
grid = pd.read_csv(OUT / "geometry_cv.csv")
assert set(pred.row) == set(va + 1) and not set(pred.row) & set(te + 1)
assert len(grid) == 56 and (grid.fpr <= 0.05).all()
for a in pd.read_csv(OUT / "geometry_metrics.csv").itertuples():
    n, i = a.inputs, a.model
    scores = grid.query("inputs == @n").groupby("model").recall.mean()
    assert a.chosen == (i == scores.idxmax()) and np.isclose(a.cv, scores[i])
    cols = NINE if n == 9 else FIELDS
    p = model[n, i].predict_proba(X[cols].iloc[va])[:, 1]
    sub = pred.query("inputs == @n and model == @i")
    np.testing.assert_array_equal(sub.row, va + 1)
    np.testing.assert_allclose(p, sub.score)
    t, r, f = operating_point(y[va], p)
    assert np.isclose(t, a.threshold) and f <= 0.05
    for name, value in evaluate(y[va], p, t).items():
        assert np.isclose(value, getattr(a, name))
    if not i:
        src = pd.read_csv(OUT / "thresholds.csv").set_index("method")
        assert np.isclose(r, src.loc["Nine" if n == 9 else "HGB", "val_recall"])
print("Validation scores, thresholds, selected models and split verified.")
