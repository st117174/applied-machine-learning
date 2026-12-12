"""Constrained generation of literal option text. Indices only serialize choices."""

import gc
import json

import mlx.core as mx
import pandas as pd

from grade import grade
from isolated import split_table
from practice import compose
from reference import lookup
from resources import OUT
from study_input import compact, identifier, prompt, spec
from study_recall import sample
from worked import answer, load

CAP = 28


def menu(e, q):
    parsed = split_table(q)
    if not parsed:
        return None
    _, labels, choices = parsed
    choices = [" ".join(c.split()) for c in choices]
    continuations = [tuple(e.encode(" " + value) + [e.eos[0]]) for value in choices]
    if len(set(continuations)) != len(choices) or max(map(len, continuations)) > CAP:
        return None
    evidence = lookup(compact(q))
    text = "Химия. Для каждой позиции укажите точный текст подходящего варианта из списка.\n"
    if evidence:
        text += "Справка:\n" + evidence + "\n"
    text += "Задача:\n" + compact(q)
    chat = e.template.render(
        messages=[dict(role="user", content=text)],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return e.encode(chat + "Решение:"), labels, continuations


def select(e, q, cfg):
    spec_q = spec(q)
    material = menu(e, q)
    if not material:
        mode = cfg["modes"]["table"]
        ids = prompt(e, q, mode)
        raw, solution = answer(e, ids, spec_q, mode, q, cfg["policy"])
        return dict(
            raw=raw,
            route="fallback",
            prompt_hash=identifier(ids),
            tokens=len(solution),
            generated_hash=identifier(solution),
        )
    ids, labels, choices = material
    cache = e.model.make_cache()
    e.model.model(mx.array([ids]), cache=cache)
    raw = ""
    generated = []
    prefixes = []
    for label in labels:
        branch = e.model.make_cache()
        for target, source in zip(branch, cache):
            target.state = list(source.state)
        last = e.encode(" " + label + " —")
        prefixes += last
        active = list(range(len(choices)))
        for position in range(CAP):
            tokens = sorted(set(choices[i][position] for i in active))
            if len(tokens) == 1:
                token = tokens[0]
            else:
                h = e.model.model(mx.array([last]), cache=branch)[:, -1]
                logits = e.head(h)[0, mx.array(tokens)]
                token = tokens[mx.argmax(logits).item()]
                last = []
            last.append(token)
            generated.append(token)
            active = [i for i in active if choices[i][position] == token]
            if token == e.eos[0]:
                break
        assert len(active) == 1 and token == e.eos[0]
        raw += str(active[0] + 1)
    return dict(
        raw=raw,
        route="text",
        prompt_hash=identifier(ids + prefixes),
        tokens=len(generated),
        generated_hash=identifier(generated),
    )


def compare():
    cfg = json.loads((OUT / "block_selection.json").read_text())
    valid = {
        str(i): r
        for i, r in enumerate(r for r in compose() if r["split"] == "valid")
        if r["kind"] == "match"
    }
    train = {i: r for i, r in sample().items() if r["kind"] == "match"}
    rows = []
    for name, file in [("base", None), ("adapted", OUT / "worked.safetensors")]:
        e = load(file)
        for tag, group in [("valid", valid), ("train", train)]:
            if tag == "train" and name == "base":
                continue
            for code, r in group.items():
                hit = select(e, r["question"], cfg)
                points = grade(hit["raw"], r["key"], r["maximum"], r["order"])
                rows.append(
                    dict(
                        code=code,
                        model=name,
                        split=tag,
                        **hit,
                        maximum=r["maximum"],
                        score=points,
                        full=int(points == r["maximum"]),
                        key=r["key"],
                    )
                )
            print(tag, name, "finished", flush=True)
        del e
        gc.collect()
        mx.clear_cache()
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "block_verbal.csv", index=False)
    print(frame.groupby(["model", "split"])[["score", "full"]].sum())
    before = pd.read_csv(OUT / "block_rows.csv")
    old = before[before.policy == cfg["policy"]].groupby("model").score.sum()
    new = frame[frame.split == "valid"].groupby("model").score.sum()
    print(
        "Selected for additional comparison",
        bool(new.adapted > old.adapted and new.base >= old.base),
    )


if __name__ == "__main__":
    compare()
