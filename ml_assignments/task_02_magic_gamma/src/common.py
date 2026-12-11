"""Data integrity, group splits and operating points for the MAGIC experiment."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
CFG = json.loads((ROOT / "config/experiment.json").read_text())
FIELDS = "fLength fWidth fSize fConc fConc1 fAsym fM3Long fM3Trans fAlpha fDist".split()
NINE = [name for name in FIELDS if name != "fAlpha"]
SEED = CFG["seed"]


def load_data():
    path = ROOT / "data/magic04.data"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a":
        raise ValueError("Unexpected MAGIC data checksum")
    frame = pd.read_csv(path, header=None, names=[*FIELDS, "label"])
    X = frame[FIELDS]
    y = frame.label.map({"g": 1, "h": 0})
    if y.isna().any() or not np.isfinite(X).all().all():
        raise ValueError("Unknown label or non-finite measurement")
    groups = X.groupby(NINE, sort=False).ngroup().to_numpy()
    return X, y.to_numpy(dtype=int), groups


def partition(X, y, groups):
    def blocks(rows, count, seed):
        splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed)
        return splitter.split(X.iloc[rows], y[rows], groups[rows])

    rows = np.arange(len(y))
    remaining, test = next(blocks(rows, 5, SEED))
    train_local, val_local = next(blocks(remaining, 4, SEED + 1))
    train, val = remaining[train_local], remaining[val_local]
    folds = list(blocks(train, CFG["folds"], SEED + 2))
    return train, val, test, folds


def operating_point(y, scores):
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    admissible = np.flatnonzero(fpr <= CFG["background_limit"])
    # ROC thresholds descend. The first maximum has the lowest FPR.
    idx = admissible[np.argmax(recall[admissible])]
    threshold = thresholds[idx]
    if not np.isfinite(threshold):
        threshold = np.nextafter(float(np.max(scores)), np.inf)
    return float(threshold), float(recall[idx]), float(fpr[idx])


def score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def cv_recall(model, X, y):
    return operating_point(y, score(model, X))[1]


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
