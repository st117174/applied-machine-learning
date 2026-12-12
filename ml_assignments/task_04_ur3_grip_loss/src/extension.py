"""Cycle-level model selection with disjoint early stopping and scoring groups."""

from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from dataset import OUT, dataset
from experiment import assess, dump, save
from network import fit
from signals import Signals
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# mode, width, rate, dropout, exponent of class imbalance, weight decay
NETWORKS = [
    (0, 32, 0.01, 0, 1, 0.0001),
    (1, 32, 0.01, 0, 1, 0.0001),
    (2, 32, 0.01, 0, 1, 0.0001),
    (1, 64, 0.003, 0.2, 0.5, 0.001),
    (2, 64, 0.003, 0.2, 0.5, 0.001),
    (2, 32, 0.003, 0.1, 1, 0.001),
    (0, 64, 0.003, 0.2, 0.5, 0.001),
    (2, 64, 0.003, 0.2, 0, 0.001),
]
TREES = [
    (0, 15, 100, 20, "balanced"),
    (1, 7, 90, 25, "balanced"),
    (2, 7, 125, 30, None),
    (2, 15, 100, 15, "balanced"),
]


def transform(x, a, mode):
    pipe = make_pipeline(SimpleImputer(strategy="median"), Signals(mode), StandardScaler())
    pipe.fit(x.iloc[a])
    return pipe.transform(x), pipe


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df, x, y, B = dataset()
    train, val = B["train"], B["valid"]
    groups = df.cycle.to_numpy()
    scores, logs, history, folds = [], [], [], []

    def network(k, a, b, seed, fold):
        mode, width, rate, dropout, exponent, wd = NETWORKS[k]
        z, pipe = transform(x, a, mode)
        state, info, log, p = fit(
            z, y, a, b, seed=seed, width=width, lr=rate, dropout=dropout, exponent=exponent, wd=wd
        )
        key = f"g{fold}_{k}_{seed}"
        logs.append(
            dict(
                key=key, fold=fold, config=k, mode=mode, dropout=dropout, exponent=exponent, **info
            )
        )
        history.extend(dict(key=key, **row) for row in log)
        if fold == -1:
            torch.save(state, OUT / "weights" / f"group_{seed}.pt")
            joblib.dump(pipe, OUT / "group_pipe.joblib")
        return p

    def boost(k, a, final=False):
        mode, leaves, steps, minimum, balance = TREES[k]
        z, pipe = transform(x, a, mode)
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=steps,
            learning_rate=0.07,
            early_stopping=False,
            min_samples_leaf=minimum,
            class_weight=balance,
            l2_regularization=1,
            random_state=424,
        ).fit(z[a], y[a])
        if final:
            joblib.dump((pipe, model), OUT / "group_tree.joblib", compress=3)
        return model.predict_proba(z)[:, 1]

    def split(t, seed):
        for u, v in StratifiedGroupKFold(4, shuffle=True, random_state=seed).split(
            x.iloc[t], y[t], groups[t]
        ):
            if len(set(y[t[v]])) == 2:
                yield t[u], t[v]

    for fold, (u, c) in enumerate(split(train, 438)):
        a, b = next(split(u, 443 + fold))
        for label, idx in [("fit", a), ("stop", b), ("score", c)]:
            folds.extend(dict(fold=fold, row=i, cycle=groups[i], role=label) for i in idx)
        for family, grid in [("net", NETWORKS), ("tree", TREES)]:
            for k in range(len(grid)):
                p = network(k, a, b, 424, fold) if family == "net" else boost(k, u)
                scores.append(
                    dict(fold=fold, family=family, config=k, ap=average_precision_score(y[c], p[c]))
                )
        print(fold, len(c), sum(y[c]), flush=True)
    assert fold == 3
    cv = pd.DataFrame(scores)
    means = cv.groupby(["family", "config"]).ap.mean()
    chosen = {f: int(means[f].idxmax()) for f in ["net", "tree"]}
    print(means, chosen, flush=True)
    pred = {
        f"seed{s}": network(chosen["net"], train, val, s, -1).astype(float) for s in range(424, 429)
    }
    pred["net"] = np.mean(list(pred.values()), axis=0)
    pred["tree"] = boost(chosen["tree"], train, True)
    save("group_folds", folds)
    save("group_cv", scores)
    save("group_runs", logs)
    save("group_history", history)
    save("group_predictions", dict(row=df.Num, **pred))
    assess(y, B, df, pred, prefix="group_")
    dump("group_selection", dict(**chosen, elapsed=perf_counter() - start))


if __name__ == "__main__":
    main()
