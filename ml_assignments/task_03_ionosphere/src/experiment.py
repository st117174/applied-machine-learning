"""Repeated grouped reconstructions and a separate descriptive clustering study."""

import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 325


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def data():
    file = ROOT / "data/ionosphere.data"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd"
    )
    return pd.read_csv(file, header=None)


def compare(ref, basis):
    # Average squared principal cosine, invariant to signs and orthogonal rotations.
    q, r = [np.linalg.qr(a.T)[0] for a in (ref, basis)]
    return np.square(q.T @ r).sum() / q.shape[1]


def reduce_channels(raw, groups):
    records, likelihood, load, stab, splits, projected, spec = [], [], [], [], [], [], []
    base = {}

    def track(method, k, mat):
        ref = base.setdefault((method, k), mat)
        stab.append(dict(split=b, method=method, k=k, overlap=compare(ref, mat)))

    cv = GroupShuffleSplit(20, test_size=0.2, random_state=SEED)
    for b, (train, test) in enumerate(cv.split(raw, groups=groups)):
        x = raw[:, 2:]
        assert np.all(np.flatnonzero(raw[train].std(0) == 0) == [1])
        splits.extend(
            dict(
                split=b,
                row=i,
                group=groups[i],
                test=int(i in test),
                binary_mean=raw[train, 0].mean(),
            )
            for i in range(len(x))
        )
        for kind, values in [("center", x), ("binary", raw[:, np.arange(34) != 1]), ("scale", x)]:
            scaler = StandardScaler(with_std=kind != "center").fit(values[train])
            z = scaler.transform(values)
            p = PCA(svd_solver="full").fit(z[train])
            scores = p.transform(z)
            for k, share in enumerate(p.explained_variance_ratio_, 1):
                spec.append(
                    dict(
                        split=b,
                        mode=kind,
                        k=k,
                        share=share,
                        total=sum(p.explained_variance_ratio_[:k]),
                    )
                )
            for k in (2, 5, 10):
                kept = scores.copy()
                kept[:, k:] = 0
                error = scaler.inverse_transform(p.inverse_transform(kept))[:, -32:] - x
                records.append(
                    dict(
                        split=b,
                        mode=kind,
                        k=k,
                        train=np.sqrt(np.mean(error[train] ** 2)),
                        test=np.sqrt(np.mean(error[test] ** 2)),
                    )
                )
        projected.append((b, test, scores[test]))
        for k in [2, 3, 5]:
            fa = FactorAnalysis(
                n_components=k, svd_method="lapack", max_iter=3000, tol=0.01, random_state=SEED
            ).fit(z[train])
            track("PCA", k, p.components_[:k])
            track("FA", k, fa.components_)
            likelihood.append(
                dict(
                    split=b,
                    k=k,
                    train=fa.score(z[train]),
                    test=fa.score(z[test]),
                    iterations=fa.n_iter_,
                )
            )
            for j in range(32):
                load.append(
                    dict(
                        split=b,
                        k=k,
                        pair=2 + j // 2,
                        channel=["Re", "Im"][j % 2],
                        noise=fa.noise_variance_[j],
                        **{f"pc{i + 1}": p.components_[i, j] for i in range(k)},
                        **{f"fa{i + 1}": fa.components_[i, j] for i in range(k)},
                    )
                )
    for name, rows in zip(
        ["splits", "spectrum", "reconstruction", "factors", "loadings", "stability"],
        [splits, spec, records, likelihood, load, stab],
    ):
        save(name, rows)
    return projected


def cluster(x):
    z = StandardScaler().fit_transform(x)
    coords = PCA(svd_solver="full").fit_transform(z)
    a = coords[:, :5]
    d = np.sort(NearestNeighbors(n_neighbors=10).fit(a).kneighbors(a)[0][:, -1])
    merges = AgglomerativeClustering(n_clusters=2, compute_distances=True).fit(a).distances_
    save("distances", dict(neighbor=d, ward=np.r_[np.nan, merges]))
    rng = np.random.default_rng(SEED)
    sets = [rng.choice(len(z), int(0.8 * len(z)), replace=False) for _ in range(20)]
    rows = []
    assignments = {"row": np.arange(len(z)), "x": coords[:, 0], "y": coords[:, 1]}

    def fit(name, method, param, v):
        def estimator():
            if method == "KM":
                return KMeans(n_clusters=param, n_init=20, random_state=SEED)
            if method == "Ward":
                return AgglomerativeClustering(n_clusters=param, linkage="ward")
            return DBSCAN(eps=param, min_samples=10)

        g = estimator().fit_predict(v)
        assignments[name] = g
        valid = g >= 0
        sizes = np.bincount(g[valid])
        ok = 1 < len(sizes) < sum(valid) and valid.mean() >= 0.5
        aris = [adjusted_rand_score(g[idx], estimator().fit_predict(v[idx])) for idx in sets]
        rows.append(
            dict(
                name=name,
                method=method,
                param=param,
                k=len(sizes),
                sizes="/".join(map(str, sorted(sizes, reverse=True))),
                noise=sum(~valid),
                silhouette=silhouette_score(v[valid], g[valid]) if ok else None,
                db=davies_bouldin_score(v[valid], g[valid]) if ok else None,
                ari=np.mean(aris),
                sd=np.std(aris, ddof=1),
            )
        )

    for m in ["KM", "Ward"]:
        for k in range(2, 7):
            fit(m + str(k), m, k, a)
    for q in (50, 75, 90):
        fit(f"D{q}", "DBSCAN", np.percentile(d, q), a)
    summary = pd.DataFrame(rows)
    chosen = [
        g.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False).name.iloc[0]
        if g.silhouette.notna().any()
        else g.name.iloc[1]
        for _, g in summary.groupby("method", sort=False)
    ]
    for k in [2, 10, 32]:
        fit(f"PC{k}", "KM", 2, coords[:, :k] if k < 32 else z)
    fit("center", "KM", 2, PCA(n_components=5, svd_solver="full").fit_transform(x))
    for row in rows:
        row["chosen"] = row["name"] in chosen
        row["agreement"] = adjusted_rand_score(assignments["KM2"], assignments[row["name"]])
    save("clusters", rows)
    save("assignments", assignments)
    return assignments


def posthoc(y, projected, assignments):
    separation = []
    for b, test, v in projected:
        mean = v.mean(axis=0)
        between = sum(
            np.sum(y[test] == c) * (v[y[test] == c].mean(0) - mean) ** 2 for c in ("g", "b")
        )
        for k, (ratio, weight) in enumerate(
            zip(between / np.sum((v - mean) ** 2, axis=0), between), 1
        ):
            separation.append(dict(split=b, pc=k, eta2=ratio, between=weight))
    save("separation", separation)
    counts = []
    for name, g in list(assignments.items())[3:]:
        for label in np.unique(g):
            counts.append(
                dict(
                    name=name,
                    cluster=label,
                    good=sum((g == label) & (y == "g")),
                    bad=sum((g == label) & (y == "b")),
                    ari=adjusted_rand_score(y, g),
                )
            )
    save("labels", counts)


if __name__ == "__main__":
    df = data()
    raw = df.iloc[:, :34].to_numpy()
    x = raw[:, 2:]
    _, groups = np.unique(x, axis=0, return_inverse=True)
    stats = dict(
        n=len(df),
        unique=int(len(set(groups))),
        unique34=len(np.unique(raw, axis=0)),
        missing=int(df.isna().sum().sum()),
        first=int(sum(raw[:, 0])),
        range=[x.min(), x.max()],
        at_boundary=int((abs(x) == 1).sum()),
        zero_rows=int(np.sum((x == 0).all(axis=1))),
        bytes=x.nbytes,
        seed=SEED,
    )
    (OUT / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    projections = reduce_channels(raw, groups)
    assignments = cluster(x)
    posthoc(df[34].to_numpy(), projections, assignments)
