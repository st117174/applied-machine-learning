"""Regenerate test predictions from all checkpoints and compare every metric."""

import numpy as np
import torch
import pandas as pd
from fields import OUT, residual, solve, rms, interpolate
from experiment import measure, model, sample, tensor
from reporting import read

torch.set_num_threads(1)
d = np.load(OUT / "fields.npz")
a = np.load(OUT / "predictions.npz")
u, m = d["u"], d["masks"]
assert u.shape == (200, 16, 64) and len(np.unique(u[:, 0], axis=0)) == 200
assert np.all(m.sum(axis=(2, 3)) == np.array([51, 102])[:, None]) and np.all(m[0] <= m[1])
assert np.array_equal(d["part"], np.repeat(["train", "valid", "test"], [140, 30, 30]))
assert rms(residual(np.ones_like(u))) == 0
for i in [0, 139, 140, 170, 199]:
    np.testing.assert_allclose(u[i], solve(d["seed"][i]))
runs = read("runs")
assert runs.trial.sum() == 3 and runs.cpu.sum() < 7200
for row in runs[~runs.trial].itertuples():
    net = model()
    net.load_state_dict(torch.load(OUT / "weights" / f"{row.model}.pt", weights_only=True))
    assert np.isclose(row.scale, rms(u[:140])) and row.stop <= 30
    for i, pct in enumerate([5, 10]):
        mask = tensor(m[i, 170:])
        for j, stored in enumerate(a[row.model + str(pct)]):
            actual = sample(
                net.eval(), row.model, tensor(u[170:] / row.scale) * mask, mask, 5000 + j
            )
            np.testing.assert_allclose(actual.numpy()[:, 0] * row.scale, stored, atol=2.0e-5)
for i, num in enumerate([5, 10]):
    np.testing.assert_allclose(interpolate(u[170], m[i, 170]), a[f"linear{num}"][0, 0])
b = pd.DataFrame(measure(u[170:], m[:, 170:], a))
pd.testing.assert_frame_equal(b, read("errors"), atol=1.0e-9)
print("Verified generator, nested observations, all saved network predictions and error records.")
