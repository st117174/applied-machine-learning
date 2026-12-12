"""Select the generation procedure exclusively on the author validation set."""

import time

import pandas as pd

from corpus import validation
from decoder import infer, prepare
from grade import grade
from resources import OUT


def result(i, r, mode, epoch, raw, n):
    value = grade(raw, r["key"], r["maximum"], r["order"])
    return dict(
        item=i,
        mode=mode,
        epoch=epoch,
        raw=raw,
        kind=r["kind"],
        key=r["key"],
        score=value,
        maximum=r["maximum"],
        full=int(value == r["maximum"]),
        draft_tokens=n,
    )


def compare(solver):
    rows = []
    contexts = {}
    valid = validation()
    for mode in ["old", "direct", "draft"]:
        tick = time.perf_counter()
        contexts[mode] = []
        for i, r in enumerate(valid):
            q = r["question"]
            if mode == "old":
                raw, _ = solver.e.generate(q, 2)
                n = 0
            else:
                ids, n = solver.conditioned(q, mode)
                contexts[mode].append((ids, n))
                raw = solver.answer(ids, infer(prepare(q)))
            rows.append(result(i, r, mode, 0, raw, n))
            if i % 5 == 4:
                print("validation", mode, i + 1, round(time.perf_counter() - tick, 2), flush=True)
        pd.DataFrame(rows).to_csv(OUT / "chemistry_baselines.csv", index=False)

    def score(mode):
        a = [r for r in rows if r["mode"] == mode]
        return sum(r["score"] for r in a), sum(r["full"] for r in a)

    mode = max(["direct", "draft"], key=score)
    print("validation points and correct", [(k, score(k)) for k in contexts], flush=True)
    return mode, contexts[mode]
