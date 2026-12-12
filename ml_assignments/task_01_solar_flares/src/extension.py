"""A paired nested comparison on the original training profiles."""

import joblib
import numpy as np
import pandas as pd
from data import FIELDS, OUT, folds, partitions, read_data, save_json
from experiment import metrics, stability
from models import design
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.pipeline import Pipeline

ALPHAS = np.array([0.32, 0.2, 0.13, 0.08, 0.05, 0.032, 0.02, 0.013, 0.008, 0.005])
MIX = [0.1, 0.3, 0.5, 0.7, 0.9]


def search(X, y, groups, train, outer):
    stats = []
    for basis in ["add", "physical", "pair"]:
        errors = np.zeros((len(MIX), len(ALPHAS)))
        for a, b in folds(train, groups):
            prep = design(basis)
            z = prep.fit_transform(X.iloc[a])
            v = prep.transform(X.iloc[b])
            center = y[a].mean()
            for j, rho in enumerate(MIX):
                _, coef, _ = enet_path(
                    z, y[a] - center, alphas=ALPHAS, l1_ratio=rho, tol=1e-7, max_iter=50000
                )
                errors[j] += np.sum((v @ coef + center - y[b, None]) ** 2, axis=0)
        for j, rho in enumerate(MIX):
            for k, alpha in enumerate(ALPHAS):
                stats.append(
                    dict(
                        outer=outer,
                        basis=basis,
                        rho=rho,
                        alpha=alpha,
                        rmse=np.sqrt(errors[j, k] / len(train)),
                    )
                )
    best = min(stats, key=lambda s: s["rmse"])
    model = Pipeline(
        [
            ("basis", design(best["basis"])),
            (
                "reg",
                ElasticNet(alpha=best["alpha"], l1_ratio=best["rho"], tol=1e-7, max_iter=50000),
            ),
        ]
    )
    return model.fit(X.iloc[train], y[train]), stats, best


def main():
    df = read_data()
    X, y = df[FIELDS], df.C.to_numpy(dtype=float)
    g, tr, te, tf = partitions(df)
    pred = np.full(len(y), np.nan)
    records, choices = [], []
    for k, (a, b) in enumerate(folds(tr, g)):
        m, rows, s = search(X, y, g, a, k)
        choices.append(s)
        records.extend(rows)
        pred[b] = m.predict(X.iloc[b])
    old = (
        pd.read_csv(OUT / "nested_predictions.csv", float_precision="round_trip")
        .set_index("row")
        .loc[tr + 1]
        .prediction.to_numpy()
    )
    scores = {"previous": metrics(y[tr], old), "expanded": metrics(y[tr], pred[tr])}
    prefer = "expanded" if scores["expanded"]["rmse"] < scores["previous"]["rmse"] else "previous"
    lens = np.unique(g[tr])
    per = np.array(
        [
            [len(z), np.sum((old[z] - y[tr][z]) ** 2), np.sum((pred[tr][z] - y[tr][z]) ** 2)]
            for v in lens
            for z in [np.flatnonzero(g[tr] == v)]
        ]
    )
    draws = per[np.random.default_rng(1281).integers(len(lens), size=(2000, len(lens)))].sum(1)
    delta = np.sqrt(draws[:, 2] / draws[:, 0]) - np.sqrt(draws[:, 1] / draws[:, 0])
    model, rows, best = search(X, y, g, tr, -1)
    records.extend(rows)
    pd.DataFrame(records).to_csv(OUT / "refinement_grid.csv", index=False)
    stability(X, y, tr, g, None, fitted=model, prefix="refinement_")
    builder = model["basis"]
    pd.DataFrame(
        dict(
            feature=builder.get_feature_names_out(),
            standardized=model["reg"].coef_,
            raw=model["reg"].coef_ / builder["scale"].scale_,
        )
    ).to_csv(OUT / "refinement_coefficients.csv", index=False)
    joblib.dump(model, OUT / "refined.joblib")
    baseline = joblib.load(OUT / "model.joblib")
    result = []
    outputs = []
    for split, idx in [("nested", tr), ("train", tr), ("test", te), ("transfer", tf)]:
        pair = (
            (old, pred[tr])
            if split == "nested"
            else (baseline.predict(X.iloc[idx]), model.predict(X.iloc[idx]))
        )
        for key, p in zip(["previous", "expanded"], pair):
            result.append(dict(split=split, method=key, **metrics(y[idx], p)))
            outputs.extend(
                dict(row=i + 1, split=split, method=key, y=y[i], prediction=v)
                for i, v in zip(idx, p)
            )
    pd.DataFrame(outputs).to_csv(OUT / "refinement_predictions.csv", index=False)
    pd.DataFrame(result).to_csv(OUT / "refinement_metrics.csv", index=False)
    save_json(
        OUT / "refinement.json",
        dict(
            preferred=prefer,
            inner=choices,
            best=best,
            interval=np.quantile(delta, [0.025, 0.975]).tolist(),
            seed=1281,
        ),
    )
    print(prefer, best, flush=True)


if __name__ == "__main__":
    main()
