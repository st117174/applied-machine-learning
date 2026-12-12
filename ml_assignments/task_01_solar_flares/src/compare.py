"""Compare procedures at locked settings. All selection takes place in training."""

import json

import joblib
import numpy as np
import pandas as pd

from components import PLAN
from data import FIELDS, OUT, ROOT, partitions, read_data
from evaluate import archive, intervals, scores
from train import digest
from weighted import FAMILIES


def load_procedure():
    info = json.loads((OUT / "weighted_fit.json").read_text())
    for name, value in info["hashes"].items():
        if digest(ROOT / name) != value:
            raise ValueError(f"Run no longer matches {name}")
    return info["procedure"], joblib.load(OUT / "weighted.joblib")


def compare():
    choice, fit = load_procedure()
    initial = pd.read_csv(OUT / "forecasts.csv", float_precision="round_trip")
    data = read_data()
    profiles, t, s, f = partitions(data)
    other = archive(profiles)
    frames = []
    for split, block in initial.groupby("split", sort=False):
        if split == "nested":
            raw = pd.read_csv(OUT / "weighted_outer.csv", float_precision="round_trip")
        else:
            x = other if split == "archive" else data.iloc[block.row - 1][FIELDS]
            np.testing.assert_array_equal(x.index + 1, block.row)
            values = fit.components(x)
            raw = block[["row", "repeat", "y", "prediction"]].rename(
                columns={"prediction": "original"}
            )
            raw["weighted"] = values[:, :2].sum(axis=1)
            raw["direct"] = values[:, 2]
        frame = block[
            ["row", "repeat", "split", "profile", "mean", "prior", "y", "prediction"]
        ].merge(raw[["row", "repeat", "y", *FAMILIES]], on=["row", "repeat", "y"], validate="1:1")
        assert len(frame) == len(block)
        np.testing.assert_allclose(frame.original, frame.prediction)
        frames.append(frame.drop(columns=["prediction"]))
    result = pd.concat(frames, ignore_index=True)
    result["selected"] = result[choice]
    result.to_csv(OUT / "comparison_predictions.csv", index=False)
    summary = []
    paired = []
    rng = np.random.default_rng(PLAN["resampling_seed"] + 1)
    for split, frame in result.groupby("split", sort=False):
        if split != "train":
            paired.extend(
                dict(split=split, **v)
                for v in intervals(frame, rng, ["mean", "prior", "original", "weighted", "direct"])
            )
        for key in ["mean", "prior", *FAMILIES]:
            summary.append(dict(split=split, **scores(frame, key)))
    pd.DataFrame(paired).to_csv(OUT / "direct_intervals.csv", index=False)
    totals = initial[initial.split.isin(["test", "transfer", "archive"])].copy()
    totals["active"] = totals.y.gt(0).astype(int)
    totals["second"] = totals.y - totals.active
    totals.groupby("split")[
        ["active", "occurrence", "second", "excess", "y", "prediction", "prior"]
    ].sum().to_csv(OUT / "totals.csv")
    table = pd.DataFrame(summary)
    table.to_csv(OUT / "comparison.csv", index=False)
    print("Selected on outer training folds:", choice)
    print(table[["split", "model", "mae", "rmse", "r2"]].round(5).to_string(index=False))


if __name__ == "__main__":
    compare()
