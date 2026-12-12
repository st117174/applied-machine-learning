"""Compare image geometry on training folds. No test inference."""

import joblib
import numpy as np
import pandas as pd
from common import FIELDS, NINE, OUT, SEED, load_data, operating_point
from evaluate import evaluate
from geometry import CameraShape
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.pipeline import make_pipeline

PARAMS = [
    (180, 31, 0, 20, 1),
    (180, 31, 0, 20, 1),
    (320, 15, 2, 30, 1),
    (210, 31, 1, 25, 2),
    (170, 63, 3, 20, 1),
    (300, 31, 4, 50, 1),
]


def candidate(j):
    if j == len(PARAMS):
        return VotingClassifier(
            [(str(i), candidate(i)) for i in range(1, len(PARAMS))], voting="soft"
        )
    steps, leaves, penalty, minimum, weight = PARAMS[j]
    h = HistGradientBoostingClassifier(
        max_iter=steps,
        learning_rate=0.05,
        max_leaf_nodes=leaves,
        l2_regularization=penalty,
        min_samples_leaf=minimum,
        class_weight={0: weight, 1: 1},
        early_stopping=False,
        random_state=SEED,
    )
    return make_pipeline(CameraShape(), h) if j else h


def run():
    x, y, _ = load_data()
    split = pd.read_csv(OUT / "splits.csv")
    tr = np.flatnonzero(split.partition == "train")
    va = np.flatnonzero(split.partition == "validation")
    cv, stats, outputs, weights = [], [], [], {}
    for cols in [NINE, FIELDS]:
        n = len(cols)
        X = x[cols]
        quality = []
        for k in sorted(split.fold.iloc[tr].unique()):
            sel = split.fold.iloc[tr].to_numpy() == k
            a, b = tr[~sel], tr[sel]
            scores = [
                candidate(i).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
                for i in range(len(PARAMS))
            ]
            scores.append(np.mean(scores[1:], axis=0))
            quality.append([])
            for i, s in enumerate(scores):
                _, r, f = operating_point(y[b], s)
                cv.append(dict(inputs=n, model=i, fold=k, recall=r, fpr=f))
                quality[-1].append(r)
        means = np.mean(quality, axis=0)
        winner = int(np.argmax(means))
        print(n, means, winner, flush=True)
        for i in sorted({0, winner}):
            model = candidate(i).fit(X.iloc[tr], y[tr])
            weights[n, i] = model
            s = model.predict_proba(X.iloc[va])[:, 1]
            t, _, _ = operating_point(y[va], s)
            stats.append(
                dict(
                    inputs=n,
                    model=i,
                    chosen=i == winner,
                    cv=means[i],
                    sd=np.std(quality, axis=0)[i],
                    threshold=t,
                    **evaluate(y[va], s, t),
                )
            )
            outputs.extend(dict(row=row + 1, inputs=n, model=i, score=v) for row, v in zip(va, s))
    pd.DataFrame(cv).to_csv(OUT / "geometry_cv.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "geometry_metrics.csv", index=False)
    pd.DataFrame(outputs).to_csv(OUT / "geometry_validation.csv", index=False)
    joblib.dump(weights, OUT / "geometry.joblib", compress=3)


if __name__ == "__main__":
    run()
