"""Choose sequence or row-wise decoding before running the exam papers."""

import pandas as pd

from benchmark import result
from corpus import validation
from decoder import respond
from resources import OUT


def compare_rows(solver, mode, contexts):
    items = []
    for i, (r, (ids, n)) in enumerate(zip(validation(), contexts, strict=True)):
        if r["kind"] != "match":
            continue
        for flag in [False, True]:
            raw = respond(solver, r["question"], ids, None, flag)
            items.append(dict(by_row=flag, **result(i, r, mode, 0, raw, n)))
        print(i, items[-2]["score"], items[-1]["score"], flush=True)
    data = pd.DataFrame(items)
    data.to_csv(OUT / "chemistry_matching.csv", index=False)
    score = data.groupby("by_row")[["score", "full"]].sum()
    print(score.reset_index().to_string(index=False), flush=True)
    return tuple(score.loc[True]) > tuple(score.loc[False])
