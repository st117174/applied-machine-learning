"""Evaluate the frozen operating points on one held-out test partition."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from common import CFG, FIELDS, NINE, OUT, SEED, load_data, score


def evaluate(y, scores, threshold):
    prediction = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    precision, recall, _ = precision_recall_curve(y, scores)
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction),
        "f1": f1_score(y, prediction),
        "fpr": fp / (fp + tn),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": auc(recall, precision),
        "ap": average_precision_score(y, scores),
    }


def paired_intervals(data, accepted, winner):
    # Reuse the same resampled groups for both methods and all contrasts.
    rng = np.random.default_rng(SEED + 3)
    comparisons = [(winner, "Angle"), (winner, "Nine"), ("Nine", "Angle")]
    rows = []
    for label, metric in [(1, "recall"), (0, "fpr")]:
        mask = data.gamma.eq(label).to_numpy()
        _, group = np.unique(data.group[mask], return_inverse=True)
        size = np.bincount(group)
        totals = {name: np.bincount(group, weights=arr[mask]) for name, arr in accepted.items()}
        indices = rng.integers(len(size), size=(CFG["bootstrap_repeats"], len(size)))
        denominator = size[indices].sum(axis=1)
        for a, b in comparisons:
            difference = totals[a] - totals[b]
            estimates = difference[indices].sum(axis=1) / denominator
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "metric": metric,
                    "difference": difference.sum() / size.sum(),
                    "low": lo,
                    "high": hi,
                }
            )
    return rows


def main():
    X, y, groups = load_data()
    split = pd.read_csv(OUT / "splits.csv").partition
    selection = json.loads((OUT / "selection.json").read_text())
    thresholds = pd.read_csv(OUT / "thresholds.csv", float_precision="round_trip").set_index(
        "method"
    )
    models = joblib.load(OUT / "models.joblib")
    test = np.flatnonzero(split == "test")
    data = pd.DataFrame({"row": test + 1, "group": groups[test], "gamma": y[test]})
    accepted, metrics = {}, []
    for method, t in thresholds.iterrows():
        fields = NINE if method == "Nine" else FIELDS
        scores = (
            -X.fAlpha.iloc[test].to_numpy()
            if method == "Angle"
            else score(models[method], X.iloc[test][fields])
        )
        data[method] = scores
        accepted[method] = scores >= t.threshold
        metrics.append({"method": method, **evaluate(y[test], scores, t.threshold)})
    winner = selection["winner"]
    regimes = []
    for feature in ["fAlpha", "fSize"]:
        bounds = np.quantile(X.loc[split == "train", feature], [0.25, 0.50, 0.75])
        block = np.searchsorted(bounds, X[feature].iloc[test], side="left")
        for i in range(4):
            rows = block == i
            signal, background = rows & (y[test] == 1), rows & (y[test] == 0)
            pred = accepted[winner]
            regimes.append(
                {
                    "feature": feature,
                    "quartile": i + 1,
                    "lower": bounds[i - 1] if i else np.nan,
                    "upper": bounds[i] if i < 3 else np.nan,
                    "g": signal.sum(),
                    "h": background.sum(),
                    "fn": (~pred & signal).sum(),
                    "fp": (pred & background).sum(),
                    "miss_rate": (~pred[signal]).mean(),
                    "fpr": pred[background].mean(),
                }
            )
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    data.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(regimes).to_csv(OUT / "regimes.csv", index=False)
    pd.DataFrame(paired_intervals(data, accepted, winner)).to_csv(
        OUT / "contrasts.csv", index=False
    )
    print("Held-out evaluation complete:", len(test), "events;", len(metrics), "operating points.")


if __name__ == "__main__":
    main()
