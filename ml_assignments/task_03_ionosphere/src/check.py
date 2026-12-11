"""Independent checks for group integrity, reconstruction and silhouette domains."""

import numpy as np
from sklearn.metrics import adjusted_rand_score
from experiment import data, compare
from reporting import read

x = data().iloc[:, 2:34].to_numpy()
s = read("splits")
assert s.groupby(["split", "group"]).test.nunique().max() == 1
assert s.groupby("split").size().tolist() == [351] * 20
for i in range(20):
    a = s[s.split == i]
    tr = a[a.test == 0].row
    v = a[a.test == 1].row
    z = x - x[tr].mean(0)
    _, _, vectors = np.linalg.svd(z[tr], full_matrices=False)
    for r in read("reconstruction").query("mode=='center' & split==@i").itertuples():
        p = vectors[: r.k]
        assert np.isclose(r.test, np.sqrt(np.mean((z[v] - z[v] @ p.T @ p) ** 2)))
assert np.allclose(read("spectrum").groupby(["mode", "split"]).share.sum(), 1)
assert (read("loadings").noise > 0).all() and (read("factors").iterations < 3000).all()
assert np.isclose(compare(np.eye(2), np.eye(2)[::-1]), 1)
for r in read("clusters").itertuples():
    g = read("assignments")[r.name].to_numpy()
    assert (g < 0).sum() == r.noise and len(set(g[g >= 0])) == r.k
    assert (r.k > 1) == np.isfinite(r.silhouette)
    assert np.isclose(r.agreement, adjusted_rand_score(g, read("assignments").KM2))
assert (read("separation").eta2.between(0, 1)).all()
print("20 grouped splits, 60 SVD reconstructions, factor models and 17 partitions verified.")
