"""Apply a frozen UR3 detector to a CSV of simultaneous readings, without labels."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from core import FIELDS, digest, restore, score
from ensemble import OUT, WEIGHTS, blend
from operating_point import PRIMARY, REVIEW


def detect(frame, stage):
    missing = set(FIELDS).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    x = frame[FIELDS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if len(x) == 0 or np.isinf(x).any():
        raise ValueError("Provide at least one row and no infinite values.")
    if digest(OUT / "freeze.json") != (OUT / "freeze.sha256").read_text().split()[0]:
        raise ValueError("Inconsistent frozen specification")
    lock = json.loads((OUT / "freeze.json").read_text())
    spec = lock[stage]
    result = pd.DataFrame({"missing": np.isnan(x).sum(axis=1)})
    for name in ("A", "B"):
        forecasts = []
        for seed in lock["seeds"]:
            key = f"{stage}_{name}_{seed}"
            for suffix in (".pipe", ".pt"):
                path = WEIGHTS / (key + suffix)
                if digest(path) != lock["files"][str(path)]:
                    raise ValueError(f"Inconsistent weights or preprocessing in {path}")
            model, pipe = restore(
                key, lock["configs"][name], spec["models"][name]["dim"], seed, WEIGHTS
            )
            forecasts.append(score(model, pipe.transform(x)))
        result[name] = np.mean(forecasts, axis=0)
    result["Mix"] = blend(result.A, result.B, spec["alpha"])
    cut = spec["thresholds"]["Mix"]
    result["alarm"] = result.Mix >= cut[PRIMARY]
    result["review"] = result.Mix >= cut[REVIEW]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("updated", "early"), default="updated")
    args = parser.parse_args()
    source, target = args.input.resolve(), args.output.resolve()
    os.chdir(Path(__file__).resolve().parents[1])
    frame = pd.read_csv(source)
    result = detect(frame, args.stage)
    result.to_csv(target, index=False, mode="x")


if __name__ == "__main__":
    main()
