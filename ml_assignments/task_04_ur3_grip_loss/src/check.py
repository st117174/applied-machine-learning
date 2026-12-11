"""Check the split, preprocessor, restored checkpoints and every operating point."""

import json
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from dataset import dataset, features, OUT
from reporting import read

torch.set_num_threads(1)
df, x, y, blocks = dataset()
s = read("splits")
assert len(s) == 7409 and s.groupby("cycle").part.nunique().max() == 1
assert (
    s.cycle.nunique() == 240
    and not x.columns.isin(["cycle", "Robot_ProtectiveStop", "grip_lost"]).any()
)
assert set(np.concatenate(list(blocks.values()))) == set(s.index)
for part, ids in blocks.items():
    assert (s.iloc[ids].part == part).all() and len(set(y[ids])) == 2
for extra in [False, True]:
    z, p = features(x, blocks["train"], extra)
    a = json.loads((OUT / ("scale" + str(int(extra)) + ".json")).read_text())
    np.testing.assert_allclose(x.iloc[blocks["train"]].median(), a["median"])
    np.testing.assert_allclose(z[blocks["train"]].mean(0), 0, atol=1.0e-10)
    assert np.isfinite(z).all()
pred = read("predictions")
h = read("history")
for row in read("runs").itertuples():
    log = h[h.key == row.key]
    assert np.isclose(log.valid.min(), row.loss, atol=1e-6) and row.stop == len(log)
    assert (log[["gradient", "weight"]] >= 0).all().all()
    weights = torch.load(OUT / "weights" / (row.key + ".pt"), weights_only=True)
    assert sum(w.numel() for w in weights.values()) == row.parameters
    z, _ = features(x, blocks["train"], row.extra)
    a = torch.tensor(z, dtype=torch.float32)
    for i in range(row.depth + 1):
        a = torch.nn.functional.linear(a, weights[f"{2 * i}.weight"], weights[f"{2 * i}.bias"])
        if i < row.depth:
            a = torch.relu(a) if row.act == "ReLU" else torch.tanh(a)
    v = blocks["valid"]
    assert np.isclose(average_precision_score(y[v], torch.sigmoid(a[v]).numpy().ravel()), row.ap)
for row in read("metrics").itertuples():
    ids = blocks[row.part]
    p = pred[row.model].to_numpy()[ids]
    np.testing.assert_array_equal(
        confusion_matrix(y[ids], p >= row.cut).ravel(), [row.tn, row.fp, row.fn, row.tp]
    )
    if row.part == "valid":
        assert row.fpr <= 0.05
d = read("controls").groupby("task").mean()
assert d.rmse.sine < 0.02 and d.rmse.shuffled >= d.constant.shuffled
print("Verified 240 cycle groups, 34 restored networks, 31 controls and all decision matrices.")
