"""Choose decoding and learned parameters without accessing exam questions."""

import argparse
import gc
import json
import shutil
import time

import mlx.core as mx
import pandas as pd

from check import read
from grade import grade
from practice import compose
from resources import CACHE, OUT, REVISION, digest
from study_input import ANSWER, MODES, THOUGHT
from worked import generate, load


def optimum(frame):
    totals = frame.groupby(["epoch", "mode"])[["score", "full"]].sum()

    def quality(pair):
        k, mode = pair
        return (*totals.loc[pair], -k, -MODES.index(mode))

    return max([p for p in totals.index if p[0] == 0], key=quality), max(
        [p for p in totals.index if p[0] > 0], key=quality
    )


def compare(epoch):
    val = [r for r in compose() if r["split"] == "valid"]
    name = "base" if not epoch else "adapted"
    source = CACHE / "blocks" / f"epoch_{epoch}.safetensors"
    e = load(source if epoch else None)
    trials = []
    bank = {}
    for mode in MODES:
        begin = time.perf_counter()
        items = {i: r["question"] for i, r in enumerate(val)}
        for a in generate(e, items, mode, name, bank):
            r = val[a["code"]]
            score = grade(a["raw"], r["key"], r["maximum"], r["order"])
            trials.append(
                dict(
                    **a,
                    epoch=epoch,
                    key=r["key"],
                    score=score,
                    maximum=r["maximum"],
                    full=int(score == r["maximum"]),
                )
            )
        data = pd.DataFrame(trials)
        print(
            "validation",
            epoch,
            mode,
            "score/full",
            data.tail(len(val))[["score", "full"]].sum().tolist(),
            "seconds",
            round(time.perf_counter() - begin, 3),
            flush=True,
        )
    data.to_csv(CACHE / "blocks" / f"validation_{epoch}.csv", index=False)
    del e
    gc.collect()
    mx.clear_cache()


def select():
    path = CACHE / "blocks"
    val = pd.concat(
        [read(path / f"validation_{epoch}.csv") for epoch in range(4)], ignore_index=True
    )
    val["policy"] = "whole"
    val.to_csv(OUT / "block_validation.csv", index=False)
    base, (epoch, mode) = optimum(val)
    file = path / f"epoch_{epoch}.safetensors"
    training = read(OUT / "block_history.csv")
    assert digest(file) == training.set_index("epoch").loc[epoch, "checkpoint"]
    config = dict(
        revision=REVISION,
        mode=mode,
        epoch=int(epoch),
        base_validation_mode=base[1],
        checkpoint=digest(file),
        max_explanation=THOUGHT,
        max_answer=ANSWER,
        decoding="greedy",
    )
    shutil.copyfile(file, OUT / "worked.safetensors")
    (OUT / "block_selection.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epoch", type=int, choices=range(4))
    p.add_argument("--select", action="store_true")
    args = p.parse_args()
    if args.epoch is not None:
        compare(args.epoch)
    elif args.select:
        select()
    else:
        for i in range(4):
            compare(i)
        select()
