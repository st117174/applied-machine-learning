"""Verify separation and zero influence of hidden channels."""

import joblib
import numpy as np
import pandas as pd
from experiment import OUT, data

x = data().iloc[:, 2:34].to_numpy()


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


model = joblib.load(OUT / "pair_models.joblib")
errors = read("pair_metrics")
grid = read("pair_grid")
p = read("pair_predictions")
inner = read("pair_inner")
assert len(model) == len(errors) == 80
for b, f in read("splits").groupby("split"):
    tr = f.loc[f.test == 0, "row"].to_numpy()
    te = f.loc[f.test == 1, "row"].to_numpy()
    folds = inner[inner.split == b].merge(f[["row", "group"]], on="row")
    np.testing.assert_array_equal(np.sort(folds.row), tr)
    assert folds.groupby("group").fold.nunique().max() == 1
    saved = p[p.split == b]
    np.testing.assert_array_equal(saved.row, np.repeat(te, 32))
    np.testing.assert_allclose(saved.truth, x[te].ravel())
    for r in errors[errors.split == b].itertuples():
        s, w = model[b, r.method]
        np.testing.assert_allclose(s.mean_, x[tr].mean(0))
        assert not np.any(w[np.equal.outer(np.arange(32) // 2, np.arange(32) // 2)])
        y = s.inverse_transform(s.transform(x[te]) @ w)
        np.testing.assert_allclose(y.ravel(), saved[r.method], atol=1e-10)
        assert np.isclose(r.rmse, np.sqrt(np.mean((y - x[te]) ** 2)))
        if r.method in ("FA", "PCA"):
            a = grid[(grid.split == b) & (grid.method == r.method)].sort_values("rmse").iloc[0]
            assert (r.rank, r.penalty) == (a["rank"], a.penalty)
print("All 20 training partitions, masked predictions and inner selections verified.")
