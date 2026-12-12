"""Check the derivative, hidden-node isolation and the three restored networks."""

import numpy as np
import pandas as pd
import torch
from extension import NAMES, model, predict, scores
from fields import OUT
from inverse import prior, propagate
from reporting import read

torch.set_num_threads(1)
d = np.load(OUT / "fields.npz")
y, m = d["u"][170:], d["masks"][:, 170:]
c = np.linspace(-0.2, 0.3, 8)
v = np.linspace(0.3, 0.1, 8)
_, j = propagate(c, True)
np.testing.assert_allclose(
    (propagate(c + 1e-6 * v) - propagate(c - 1e-6 * v)) / 2e-6, j @ v, atol=2e-8
)
sparse = m * y[None]
for a, b in zip(sparse, m):
    np.testing.assert_array_equal(prior(a, b), prior(np.where(b, a, np.nan), b))
r = read("correction_runs")
assert r.iloc[:3].trial.all() and r.stop.max() <= 30 and r.cpu.sum() + read("runs").cpu.sum() < 7200
h = read("correction_history")
nets = {}
for name in NAMES:
    net = model()
    net.load_state_dict(torch.load(OUT / "weights" / f"correction_{name}.pt", weights_only=True))
    nets[name] = net
    s = r[(r.model == name) & ~r.trial].iloc[0]
    b = h[(h.model == name) & ~h.trial]
    assert len(b) == s.stop and np.isclose(b.valid.min(), s.loss)
f = predict(nets, sparse, m)
a = np.load(OUT / "correction_fields.npz")
for name, u in f.items():
    np.testing.assert_allclose(a[name], u, atol=2e-6)
pd.testing.assert_frame_equal(scores(y, m, f), read("correction_errors"), atol=2e-6)
print("Verified analytic derivatives, sensor isolation, restored weights, predictions and scores.")
