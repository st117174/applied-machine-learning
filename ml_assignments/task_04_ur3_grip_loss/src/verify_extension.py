"""Replay all selected classifiers and verify cycle separation and thresholds."""

import json

import joblib
import numpy as np
import torch
from dataset import OUT, dataset
from reporting import read
from sklearn.metrics import average_precision_score, confusion_matrix, roc_curve

torch.set_num_threads(1)
df, x, y, B = dataset()
pred = read("group_predictions")
folds = read("group_folds")
valid = B["valid"]
assert folds.groupby(["fold", "cycle"]).role.nunique().max() == 1
assert set(folds.row) == set(B["train"])
np.testing.assert_array_equal(np.sort(folds[folds.role == "score"].row), B["train"])
choice = json.loads((OUT / "group_selection.json").read_text())
for name, q in read("group_cv").groupby("family"):
    assert choice[name] == q.groupby("config").ap.mean().idxmax()
pipe = joblib.load(OUT / "group_pipe.joblib")
np.testing.assert_allclose(x.iloc[B["train"]].median(), pipe[0].statistics_)
h = read("group_history")
for r in read("group_runs").itertuples():
    log = h[h.key == r.key]
    assert len(log) == r.stop and np.isclose(log.valid.min(), r.loss, atol=1e-6)
    if r.fold != -1:
        continue
    a = torch.tensor(pipe.transform(x), dtype=torch.float32)
    weights = torch.load(OUT / "weights" / f"group_{r.seed}.pt", weights_only=True)
    for i in range(r.depth + 1):
        layer = (3 if r.dropout else 2) * i
        a = torch.nn.functional.linear(a, weights[f"{layer}.weight"], weights[f"{layer}.bias"])
        if i < r.depth:
            a = torch.relu(a)
    np.testing.assert_allclose(torch.sigmoid(a.flatten()).numpy(), pred[f"seed{r.seed}"], atol=1e-6)
np.testing.assert_allclose(pred.net, pred.filter(like="seed").mean(axis=1))
pipe, tree = joblib.load(OUT / "group_tree.joblib")
np.testing.assert_allclose(pred.tree, tree.predict_proba(pipe.transform(x))[:, 1])
for r in read("group_metrics").itertuples():
    p = pred[r.model].to_numpy()
    a, b, c = roc_curve(y[valid], p[valid], drop_intermediate=False)
    assert r.cut == c[np.argmax(b[a <= 0.05])]
    t = B[r.part]
    assert np.isclose(r.ap, average_precision_score(y[t], p[t]))
    np.testing.assert_array_equal(
        confusion_matrix(y[t], p[t] >= r.cut).ravel(), [r.tn, r.fp, r.fn, r.tp]
    )
print("All group splits, stopping criteria, five networks, tree and decisions verified.")
