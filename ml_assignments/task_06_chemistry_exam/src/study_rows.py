"""Control for the tendency to repeat an option number across matching rows."""

import gc
import json

import mlx.core as mx
import pandas as pd

from check import read
from grade import grade
from practice import compose
from resources import OUT
from study_formats import evaluate
from study_input import identifier, prompt, spec
from worked import POLICIES, answer, load


def choose(frame):
    def quality(policy):
        data = frame[frame.policy == policy]
        values = []
        for name in ("adapted", "base"):
            group = data[data.model == name]
            values.extend((group.score.sum(), group.full.sum()))
        return tuple(values)

    return max(POLICIES, key=quality)


def compare():
    cfg = json.loads((OUT / "block_selection.json").read_text())
    mode = cfg["mode"]
    valid = [r for r in compose() if r["split"] == "valid"]
    rows = []
    for label, weights in [("base", None), ("adapted", OUT / "worked.safetensors")]:
        e = load(weights)
        for i, r in enumerate(valid):
            q = r["question"]
            if spec(q).kind != "table":
                continue
            ids = prompt(e, q, mode)
            variants, solution = answer(e, ids, spec(q), mode, q, "compare")
            for policy, raw in variants.items():
                points = grade(raw, r["key"], r["maximum"], r["order"])
                rows.append(
                    dict(
                        code=i,
                        model=label,
                        policy=policy,
                        key=r["key"],
                        raw=raw,
                        maximum=r["maximum"],
                        score=points,
                        full=int(points == r["maximum"]),
                        prompt_hash=identifier(ids),
                        solution_hash=identifier(solution),
                    )
                )
            gc.collect()
            mx.clear_cache()
        print(label, "complete", flush=True)
        del e
        gc.collect()
        mx.clear_cache()
    frame = pd.DataFrame(rows)
    print(frame.groupby(["model", "policy"])[["score", "full"]].sum())
    frame.to_csv(OUT / "block_rows.csv", index=False)
    cfg["policy"] = choose(frame)
    cfg["modes"], summary = evaluate(read(OUT / "block_validation.csv"), cfg["epoch"], mode)
    summary.to_csv(OUT / "block_formats.csv", index=False)
    print(summary.groupby("group")[["common_score", "held_score", "chosen_score"]].sum())
    (OUT / "block_selection.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("Selected", cfg["policy"])


if __name__ == "__main__":
    compare()
