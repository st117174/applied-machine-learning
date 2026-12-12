"""Fit and select a rank-16 final feed-forward adapter without opening an exam."""

import gc
import json
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from benchmark import compare, result
from corpus import training, validation
from decoder import (
    ALPHABET,
    DRAFT,
    END,
    LIMIT,
    Delta,
    Solver,
    infer,
    prepare,
    respond,
    row_prompts,
)
from language import Chemistry
from matching import compare_rows
from resources import OUT, REVISION


def samples(solver, examples, contexts, by_row=False, all_letters=False):
    counter = 0
    states = []
    for j, (row, (ids, n)) in enumerate(zip(examples, contexts, strict=True)):
        if j % 10 == 0:
            gc.collect()
            mx.clear_cache()
            if j % 50 == 0:
                print(
                    "features", j, round(mx.get_active_memory() / 2**20), "MiB active", flush=True
                )
        s = infer(prepare(row["question"]))
        seq = row["key"]
        pieces = row_prompts(solver, row["question"], ids) if by_row else []
        if pieces:
            positions = range(len(pieces)) if all_letters else [counter % len(pieces)]
            counter += 1
            for index in positions:
                h, v = solver.states(pieces[index], -1, solver.e.model.make_cache())
                h, v = mx.array(np.array(h, copy=True)), mx.array(np.array(v, copy=True))
                mask = np.full((1, 12), -1e5, dtype=np.float32)
                mask[0, 1 : s.count + 1] = 0
                states.append((h, v, mx.array(mask), mx.array([int(seq[index])])))
            continue
        tokens = [ALPHABET.index(a) for a in seq]
        if END in s.allowed(seq):
            tokens.append(END)
        mask = np.full((len(tokens), 12), -1e5, dtype=np.float32)
        for i, correct in enumerate(tokens):
            allowed = s.allowed(seq[:i])
            assert correct in allowed, (j, s, seq, allowed)
            mask[i, allowed] = 0
        prompt = ids + [solver.e.rows[i] for i in tokens[:-1]]
        h, v = solver.states(prompt, len(ids) - 1, solver.e.model.make_cache())
        h, v = mx.array(np.array(h, copy=True)), mx.array(np.array(v, copy=True))
        states.append((h, v, mx.array(mask), mx.array(tokens)))
    return tuple(mx.concatenate(list(v)) for v in zip(*states))


def run(solver, mode, contexts, by_row=False):
    mx.random.seed(631)
    rng = np.random.default_rng(631)
    start = time.perf_counter()
    data = training()
    # Author explanations accompany the supervised examples in the two-stage mode.
    prompts = [solver.conditioned(r["question"], mode, solver.e.encode(r["basis"])) for r in data]
    x = samples(solver, data, prompts, by_row)
    v = samples(solver, validation(), contexts, by_row, True)
    mx.eval(x, v)
    prep = time.perf_counter() - start
    delta = Delta()
    opt = optim.AdamW(learning_rate=0.0004, weight_decay=0.01)

    def loss(net, h, z, mask, y):
        logits = solver.scores(h, z, net) + mask
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    grad = nn.value_and_grad(delta, loss)
    rows = []
    history = []
    best = None
    elapsed = 0
    for epoch in range(1, 7):
        tick = time.perf_counter()
        order = rng.permutation(len(x[0]))
        for i in range(0, len(order), 32):
            idx = mx.array(order[i : i + 32])
            error, g = grad(delta, *(a[idx] for a in x))
            opt.update(delta, g)
            mx.eval(delta.parameters(), opt.state)
        train = loss(delta, *x).item()
        val = loss(delta, *v).item()
        elapsed += time.perf_counter() - tick
        history.append(
            dict(
                epoch=epoch,
                train=train,
                valid=val,
                training_seconds=elapsed,
                encoding_seconds=prep,
                tokens=len(x[0]),
                parameters=sum(a.size for a in delta.parameters().values()),
            )
        )
        pd.DataFrame(history).to_csv(OUT / "chemistry_history.csv", index=False)
        if epoch not in [1, 3, 6]:
            continue
        batch = []
        for i, (r, (ids, n)) in enumerate(zip(validation(), contexts, strict=True)):
            answer = respond(solver, r["question"], ids, delta, by_row)
            batch.append(result(i, r, mode, epoch, answer, n))
        gc.collect()
        mx.clear_cache()
        rows.extend(batch)
        pd.DataFrame(rows).to_csv(OUT / "chemistry_validation.csv", index=False)
        score = sum(r["score"] for r in batch), sum(r["full"] for r in batch), -val
        print(epoch, score, flush=True)
        if best is None or score > best:
            chosen = epoch
            best = score
            delta.save_weights(str(OUT / "chemistry.safetensors"))
    sel = dict(
        by_row=by_row,
        mode=mode,
        epoch=chosen,
        validation=list(best[:2]),
        revision=REVISION,
        max_tokens=LIMIT,
        draft_limit=DRAFT if mode == "draft" else 0,
        peak_mib=mx.get_peak_memory() / 2**20,
        device=str(mx.default_device()),
        seconds=time.perf_counter() - start,
    )
    (OUT / "chemistry_selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    print(sel, flush=True)


def second_series(s, mode, contexts, by_row):
    if by_row:
        for ext in [".safetensors", "_history.csv", "_validation.csv", "_selection.json"]:
            (OUT / ("sequence" + ext)).write_bytes((OUT / ("chemistry" + ext)).read_bytes())
        run(s, mode, contexts, True)


if __name__ == "__main__":
    s = Solver(Chemistry())
    mode, contexts = compare(s)
    run(s, mode, contexts)
    second_series(s, mode, contexts, compare_rows(s, mode, contexts))
