"""Train block adapters on worked explanations from a frozen prefix cache."""

import argparse
import gc
import shutil
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pandas as pd
from mlx.utils import tree_flatten

from block_adapter import RANK, attach, front, loss
from language import Chemistry
from practice import SEED, compose
from resources import CACHE, OUT, REVISION, ROOT, digest
from study_input import supervision

STORE = CACHE / "blocks"
BATCH = 4
EPOCHS = 3
RATE = 0.00012


def prepare_cache(e, data, store):
    store.mkdir(exist_ok=True, parents=True)
    records = [supervision(e, r, i) for i, r in enumerate(data)]
    lengths = [len(x) + len(y) - 1 for x, y, _ in records]
    print(
        "examples",
        len(records),
        "tokens",
        sum(lengths),
        "targets",
        sum(len(y) for x, y, w in records),
        "max length",
        max(lengths),
        "max target",
        max(len(y) for x, y, w in records),
        flush=True,
    )
    assert shutil.disk_usage(store).free > sum(lengths) * 4096 + 512 * 2**20
    start = time.perf_counter()
    # Right padding does not affect a preceding causal state.
    order = np.argsort(lengths, kind="stable")
    for j in range(0, len(order), BATCH):
        group = order[j : j + BATCH]
        padded = np.full((len(group), max(lengths[i] for i in group)), e.eos[0], np.int32)
        for k, i in enumerate(group):
            x, y, w = records[i]
            padded[k, : lengths[i]] = x + y[:-1]
        z = front(e.model.model, mx.array(padded))
        buf = np.asarray(z)
        assert np.isfinite(buf).all()
        for k, i in enumerate(group):
            x, y, w = records[i]
            np.savez(
                store / f"case_{i}.npz",
                state=buf[k, : lengths[i]],
                label=np.array(y, np.int32),
                factor=np.array(w, np.float32),
            )
        del z, buf
        if j % 40 == 0:
            gc.collect()
            mx.clear_cache()
            print(
                "encoded",
                j + len(group),
                round(time.perf_counter() - start, 1),
                "s",
                mx.get_peak_memory() // 2**20,
                "MiB",
                flush=True,
            )
    return lengths, time.perf_counter() - start, sum(len(y) for x, y, w in records)


def load_batch(indices, lengths, store):
    z = np.zeros((len(indices), max(lengths[i] for i in indices), 2048), dtype=np.float16)
    row, pos, y, w = [], [], [], []
    for k, i in enumerate(indices):
        with np.load(store / f"case_{i}.npz") as r:
            x = r["state"]
            labels = r["label"]
            z[k, : len(x)] = x
            y.extend(labels)
            w.extend(r["factor"])
            row.extend([k] * len(labels))
            pos.extend(range(len(x) - len(labels), len(x)))
    return tuple(
        map(mx.array, (z, row, pos, np.array(y, dtype=np.int32), np.array(w, dtype=np.float32)))
    )


def fit(pilot=False):
    data = [r for r in compose() if r["split"] == "train"]
    if pilot:
        data = data[:12]
    mx.set_cache_limit(128 * 2**20)
    e = Chemistry()
    mx.random.seed(SEED)
    n = attach(e)
    print("device", mx.device_info()["device_name"], "parameters", n, flush=True)
    store = STORE / "pilot" if pilot else STORE
    lengths, encoding, total = prepare_cache(e, data, store)
    rng = np.random.default_rng(SEED)
    opt = optim.AdamW(learning_rate=RATE, weight_decay=0.01)
    gradient = nn.value_and_grad(e.model, loss)
    history = []
    training = 0.0
    for epoch in range(1, 2 if pilot else EPOCHS + 1):
        start = time.perf_counter()
        order = np.argsort(lengths, kind="stable")
        groups = [order[i : i + 32].copy() for i in range(0, len(data), 32)]
        for group in groups:
            rng.shuffle(group)
        batches = [group[i : i + BATCH] for group in groups for i in range(0, len(group), BATCH)]
        rng.shuffle(batches)
        sums = np.zeros(2)
        for j, group in enumerate(batches):
            batch = load_batch(group, lengths, store)
            err, g = gradient(e.model, *batch)
            g, norm = optim.clip_grad_norm(g, 1.0)
            opt.update(e.model, g)
            mx.eval(e.model.trainable_parameters(), opt.state, err, norm)
            value = float(err.item())
            assert np.isfinite([value, norm.item()]).all()
            weight = batch[-1].sum().item()
            sums += np.array([value * weight, weight])
            if j % 40 == 0:
                gc.collect()
                mx.clear_cache()
                print(
                    "epoch",
                    epoch,
                    "step",
                    j + 1,
                    "running loss",
                    round(sums[0] / sums[1], 5),
                    "peak MiB",
                    mx.get_peak_memory() // 2**20,
                    flush=True,
                )
            del batch, g
        training += time.perf_counter() - start
        checkpoint = store / f"epoch_{epoch}.safetensors"
        mx.save_safetensors(str(checkpoint), dict(tree_flatten(e.model.trainable_parameters())))
        history.append(
            dict(
                epoch=epoch,
                mean_loss=sums[0] / sums[1],
                training_seconds=training,
                encoding_seconds=encoding,
                examples=len(data),
                tokens=sum(lengths),
                targets=total,
                parameters=n,
                rank=RANK,
                learning_rate=RATE,
                batch_size=BATCH,
                seed=SEED,
                device=mx.device_info()["device_name"],
                peak_mib=mx.get_peak_memory() // 2**20,
                revision=REVISION,
                checkpoint=digest(checkpoint),
                data=digest(ROOT / "data/practice.json"),
            )
        )
        print(history[-1], flush=True)
        if not pilot:
            pd.DataFrame(history).to_csv(OUT / "block_history.csv", index=False)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--pilot", action="store_true")
    fit(arg.parse_args().pilot)
