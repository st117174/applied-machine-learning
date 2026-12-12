"""Conditional versus free decoding on training examples only."""

import gc

import mlx.core as mx
import pandas as pd

from grade import grade
from resources import OUT
from study_input import MARK, identifier, spec, supervision
from study_recall import sample
from worked import answer, load


def measure():
    e = load(OUT / "worked.safetensors")
    data = sample()
    results = []
    for j, (code, entry) in enumerate(data.items()):
        assert entry["split"] == "train"
        q = entry["question"]
        src, labels, weights = supervision(e, entry, int(code))
        mode = "explain" if int(code) % 5 == 0 else "reference"
        given = e.encode(" ".join(entry["basis"].split()))
        assert labels[: len(given)] == given
        raw, solution = answer(e, src, spec(q), mode, q)
        assisted, _ = answer(e, src + given + e.encode(MARK), spec(q), "direct", q)
        row = dict(
            code=code,
            kind=spec(q).kind,
            prompt_hash=identifier(src),
            mode=mode,
            key=entry["key"],
            maximum=entry["maximum"],
            exact_explanation=int(solution == given),
        )
        for name, value in [("generated", raw), ("provided", assisted)]:
            row[name] = value
            row[name + "_full"] = int(
                grade(value, entry["key"], entry["maximum"], entry["order"]) == entry["maximum"]
            )
        results.append(row)
        if j % 12 == 11:
            gc.collect()
            mx.clear_cache()
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "block_diagnostic.csv", index=False)
    print(frame.groupby("kind")[["exact_explanation", "generated_full", "provided_full"]].sum())
    print(frame[["exact_explanation", "generated_full", "provided_full"]].sum())


if __name__ == "__main__":
    measure()
