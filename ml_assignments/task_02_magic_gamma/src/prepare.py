"""Write the audit, event partition and training distributions before fitting."""

import numpy as np
import pandas as pd
from common import OUT, load_data, partition, save_json


def prepare():
    OUT.mkdir(exist_ok=True)
    X, y, groups = load_data()
    train, val, test, folds = partition(X, y, groups)
    splits = pd.DataFrame(
        {
            "row": np.arange(1, len(y) + 1),
            "group": groups,
            "partition": "train",
            "fold": -1,
            "gamma": y,
        }
    )
    splits.loc[val, "partition"] = "validation"
    splits.loc[test, "partition"] = "test"
    for j, (_, omitted) in enumerate(folds):
        splits.loc[train[omitted], "fold"] = j
    splits.to_csv(OUT / "splits.csv", index=False)
    counts = splits.groupby(["partition", "gamma"]).size().unstack()
    data = X.assign(gamma=y)
    audit = {
        "rows": len(X),
        "missing": int(X.isna().sum().sum()),
        "repeated_full_rows": int(data.duplicated().sum()),
        "repeated_ten_inputs": int(X.duplicated().sum()),
        "groups_nine": int(len(np.unique(groups))),
        "mixed_label_groups": int((splits.groupby("group").gamma.nunique() > 1).sum()),
        "class_counts": {k: {"h": int(r[0]), "g": int(r[1])} for k, r in counts.iterrows()},
        "angle_range": X.fAlpha.agg(["min", "max"]).tolist(),
        "angle_medians_train": [
            float(X.fAlpha.iloc[train[y[train] == c]].median()) for c in (0, 1)
        ],
    }
    save_json("audit.json", audit)
    bins = np.arange(0, 91, 5)
    hist = pd.DataFrame({"left_deg": bins[:-1], "right_deg": bins[1:]})
    for label, name in [(0, "hadron"), (1, "gamma")]:
        hist[name] = np.histogram(X.fAlpha.iloc[train[y[train] == label]], bins=bins)[0]
    hist.to_csv(OUT / "angle_histogram.csv", index=False)
    print("Partition counts before fitting (hadron, gamma)\n", counts.to_string(), flush=True)


if __name__ == "__main__":
    prepare()
