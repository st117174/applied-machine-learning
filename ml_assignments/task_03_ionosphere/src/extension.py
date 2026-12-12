"""Predict an unobserved complex pair without projecting its measured values."""

import joblib
import numpy as np
import pandas as pd
from experiment import OUT, SEED, data, save
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def weights(train):
    scaler = StandardScaler().fit(train)
    z = scaler.transform(train)
    p = PCA(svd_solver="full").fit(z)
    models = {}
    for k in (2, 5, 10):
        for penalty in (0, 0.1, 1):
            models["PCA", k, penalty] = p.components_[:k], np.ones(32), penalty
    for k in (2, 3, 5):
        f = FactorAnalysis(
            n_components=k, svd_method="lapack", max_iter=3000, tol=0.01, random_state=SEED
        ).fit(z)
        models["FA", k, 0] = f.components_, f.noise_variance_, 1.0
    # Columns for each missing pair have two exact zeros at the hidden inputs.
    transforms = {}
    for key, (basis, noise, penalty) in models.items():
        w = np.zeros((32, 32))
        for j in range(16):
            seen = np.arange(32) // 2 != j
            v = basis[:, seen]
            a = v / noise[seen]
            w[np.ix_(seen, ~seen)] = a.T @ np.linalg.solve(
                a @ v.T + penalty * np.eye(len(v)), basis[:, ~seen]
            )
        transforms[key] = w
    return scaler, transforms


def stability(x, tr, b, reference):
    z = StandardScaler().fit_transform(x[tr])
    coords = PCA(n_components=5, svd_solver="full").fit_transform(z)
    eps = np.median(NearestNeighbors(n_neighbors=10).fit(coords).kneighbors(coords)[0][:, -1])
    for key, method in [
        ("KM4", KMeans(n_clusters=4, n_init=20, random_state=SEED)),
        ("Ward5", AgglomerativeClustering(n_clusters=5, linkage="ward")),
        ("D50", DBSCAN(eps=eps, min_samples=10)),
    ]:
        a = method.fit_predict(coords)
        g = reference[key].to_numpy()[tr]
        ok = (a >= 0) & (g >= 0)
        valid = min(len(set(a[ok])), len(set(g[ok]))) >= 2
        yield dict(
            split=b,
            method=key,
            groups=len(set(a[a >= 0])),
            noise=np.mean(a < 0),
            ari=adjusted_rand_score(a, g),
            overlap=ok.mean(),
            core_ari=adjusted_rand_score(a[ok], g[ok]) if valid else np.nan,
        )


def run():
    x = data().iloc[:, 2:34].to_numpy()
    splits = pd.read_csv(OUT / "splits.csv")
    ref = pd.read_csv(OUT / "assignments.csv")
    cv, stats, outputs, check, inner = [], [], [], [], []
    fits = {}
    for b, f in splits.groupby("split"):
        tr = f.loc[f.test == 0, "row"].to_numpy()
        te = f.loc[f.test == 1, "row"].to_numpy()
        values = {}
        for h, (u, v) in enumerate(GroupKFold(3).split(x[tr], groups=f.group.to_numpy()[tr])):
            inner.extend(dict(split=b, fold=h, row=i) for i in tr[v])
            s, mat = weights(x[tr[u]])
            for key, w in mat.items():
                diff = s.inverse_transform(s.transform(x[tr[v]]) @ w) - x[tr[v]]
                values[key] = values.get(key, 0.0) + np.sum(diff**2)
        for (m, k, p), value in values.items():
            cv.append(
                dict(split=b, method=m, rank=k, penalty=p, rmse=np.sqrt(value / (32 * len(tr))))
            )
        choices = {"mean": ("mean", 0, 0), "fixed": ("PCA", 5, 0)}
        for family in ["PCA", "FA"]:
            choices[family] = min((key for key in values if key[0] == family), key=values.get)
        s, mat = weights(x[tr])
        mat["mean", 0, 0] = np.zeros((32, 32))
        predictions = {}
        for label, key in choices.items():
            w = mat[key]
            fits[b, label] = s, w
            pred = s.inverse_transform(s.transform(x[te]) @ w)
            predictions[label] = pred.ravel()
            stats.append(
                dict(
                    split=b,
                    method=label,
                    rank=key[1],
                    penalty=key[2],
                    rmse=np.sqrt(np.mean((pred - x[te]) ** 2)),
                )
            )
        outputs.append(
            pd.DataFrame(
                dict(
                    split=b,
                    row=np.repeat(te, 32),
                    channel=np.tile(np.arange(32), len(te)),
                    truth=x[te].ravel(),
                    **predictions,
                )
            )
        )
        check.extend(stability(x, tr, b, ref))
    save("pair_inner", inner)
    save("pair_grid", cv)
    save("pair_metrics", stats)
    save("refit_clusters", check)
    pd.concat(outputs).to_csv(OUT / "pair_predictions.csv", index=False)
    joblib.dump(fits, OUT / "pair_models.joblib", compress=3)
    print(
        pd.DataFrame(stats).groupby(["method", "rank", "penalty"]).rmse.agg(["mean", "std", "size"])
    )
    print(pd.DataFrame(check).groupby("method").mean())


if __name__ == "__main__":
    run()
