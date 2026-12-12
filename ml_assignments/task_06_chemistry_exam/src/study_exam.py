"""Blind paired decoding. Write all 8 answer sheets before scoring."""

import gc
import json
import time

import mlx.core as mx
import pandas as pd

from extract import identify, parse
from resources import HASH, OUT, PRACTICE, digest, paper, practice_pdf
from solve import new_questions
from worked import generate, load


def documents():
    for y in HASH:
        yield str(y), paper(y)
    for code in PRACTICE:
        yield code, practice_pdf(code)


def questions(path):
    items = parse(path)
    if identify(path) in (2025, 2026):
        items.pop("16", None)
    return items


def run():
    config = json.loads((OUT / "block_selection.json").read_text())
    weights = OUT / "worked.safetensors"
    assert digest(weights) == config["checkpoint"]
    inputs = {k: questions(p) for k, p in documents()}
    sheets = []
    examples = []
    timer = []
    for label, checkpoint in [("base", None), ("adapted", weights)]:
        engine = load(checkpoint)
        bank = {}
        for code, items in inputs.items():
            n = len(bank)
            start = time.perf_counter()
            for item in generate(engine, items, config["modes"], label, bank, config["policy"]):
                sheets.append(dict(year=code, **item))
            timer.append(
                dict(
                    year=code,
                    model=label,
                    count=len(items),
                    unique_prompts=len(bank) - n,
                    seconds=time.perf_counter() - start,
                )
            )
            print(timer[-1], flush=True)
        examples.extend(
            generate(engine, new_questions(), config["modes"], label, policy=config["policy"])
        )
        del engine
        gc.collect()
        mx.clear_cache()
    pd.DataFrame(sheets).to_csv(OUT / "block_outputs.csv", index=False)
    pd.DataFrame(examples).to_csv(OUT / "block_new.csv", index=False)
    pd.DataFrame(timer).to_csv(OUT / "block_time.csv", index=False)


if __name__ == "__main__":
    run()
