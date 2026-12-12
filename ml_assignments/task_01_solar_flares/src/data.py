"""Read the pinned UCI file and allocate entire predictor profiles to splits."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "config/experiment.json").read_text())
OUT = ROOT / "results"
FIELDS = [
    "zurich",
    "largest",
    "distribution",
    "activity",
    "evolution",
    "previous",
    "historical",
    "this_pass",
    "area",
    "spot_area",
]
CATEGORIES = [
    list("ABCDEFH"),
    list("XRSAHK"),
    list("XOIC"),
    list("12"),
    list("123"),
    list("123"),
    list("12"),
    list("12"),
    list("12"),
    list("12"),
]
REFERENCE = ["B", "X", "X", "1", "2", "1", "2", "2", "1", "1"]
DIGEST = "78fdb7a42bfc9c8c3fffc81624b18a700a2e2aeca7a47e3c1f4939c830b41832"


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_data():
    path = ROOT / "data/flare.data2"
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected checksum for flare.data2")
    data = pd.read_csv(
        path, sep=r"\s+", skiprows=1, header=None, names=FIELDS + ["C", "M", "X"], dtype=str
    )
    if data.shape != (1066, 13) or data.isna().any().any():
        raise ValueError("Unexpected shape or missing values")
    for field, categories in zip(FIELDS, CATEGORIES):
        if not set(data[field]).issubset(categories):
            raise ValueError(f"Undocumented level in {field}")
    for field in ("C", "M", "X"):
        if not data[field].str.fullmatch(r"[0-9]+").all():
            raise ValueError(f"Invalid event count in {field}")
        data[field] = data[field].astype(int)
    return data


def partitions(data):
    groups = data[FIELDS].agg("|".join, axis=1).to_numpy()
    transfer = np.flatnonzero(data.zurich == C["transfer_class"])
    pool = np.flatnonzero(data.zurich != C["transfer_class"])
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=C["test_group_fraction"], random_state=C["seed"]
    )
    inner_train, inner_test = next(splitter.split(pool, groups=groups[pool]))
    train, test = pool[inner_train], pool[inner_test]
    return groups, train, test, transfer


def folds(index, groups):
    return [
        (index[a], index[b]) for a, b in GroupKFold(C["folds"]).split(index, groups=groups[index])
    ]
