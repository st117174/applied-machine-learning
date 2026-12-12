"""Greedy decoding from model weights only. The key file is never opened here."""

import gc
import hashlib
import json
import re

import mlx.core as mx
import numpy as np

from block_adapter import attach
from decoder import ALPHABET, END
from language import Chemistry
from resources import OUT, digest
from study_input import ANSWER, MARK, THOUGHT, identifier, prompt, spec


def load(path=None):
    mx.set_cache_limit(128 * 2**20)
    e = Chemistry()
    if path:
        attach(e, path)
    e.digits = e.model.model.embed_tokens(e.ids).astype(mx.float32)
    mx.eval(e.digits)
    return e


POLICIES = ("whole", "rows", "centered")


def positions(e, ids, q, form, cache, last, mode, solution):
    if mode == "direct":
        # In direct mode the prompt already ends in the answer label.
        e.model.model(mx.array([ids]), cache=cache)
        extra = []
    else:
        extra = last[: -len(e.encode(MARK))] if len(solution) == THOUGHT else []
    scores = []
    parts = dict(re.findall(r"(?:^|\n)([АБВГ])\)\s*([^\n|]*)", q))
    for letter in "АБВГ"[: form.size]:
        value = re.split(r"\s+[1-9]\)", parts.get(letter, ""))[0].strip()
        suffix = extra + e.encode(f"\nПозиция {letter}) {value}. Номер соответствующего варианта: ")
        branch = e.model.make_cache()
        for target, source in zip(branch, cache):
            target.state = list(source.state)
        h = e.model.model(mx.array([suffix]), cache=branch)[:, -1]
        z = (h.astype(mx.float32) @ e.digits.T)[0, 1 : form.count + 1]
        scores.append(np.asarray(z))
    z = np.stack(scores)

    def digits(s):
        return "".join(map(str, 1 + s.argmax(axis=1)))

    return {"rows": digits(z), "centered": digits(z - 0.75 * z.mean(axis=0))}


def answer(e, ids, form, mode, q="", policy="whole"):
    cache = e.model.make_cache()
    last = ids
    solution = []
    if mode != "direct":
        # The model can generate its own line of working. A line break opens the
        # answer field. Never copy digits out of a natural language explanation.
        for _ in range(THOUGHT):
            h = e.model.model(mx.array([last]), cache=cache)[:, -1]
            word = mx.argmax(e.head(h), axis=-1).item()
            if word in e.eos or "\n" in e.tok.decode([word], skip_special_tokens=False):
                last = e.encode(MARK)
                break
            solution.append(word)
            last = [word]
        else:
            last = last + e.encode(MARK)
    alternatives = {}
    if policy != "whole" and form.kind == "table":
        alternatives = positions(e, ids, q, form, cache, last, mode, solution)
        if policy in alternatives:
            return alternatives[policy], solution
        if mode == "direct":
            cache = e.model.make_cache()
    raw = ""
    for _ in range(ANSWER):
        legal = form.allowed(raw)
        if not legal:
            break
        h = e.model.model(mx.array([last]), cache=cache)[:, -1]
        z = (h.astype(mx.float32) @ e.digits.T)[0, mx.array(legal)]
        choice = legal[mx.argmax(z).item()]
        if choice == END:
            break
        raw += ALPHABET[choice]
        last = [e.rows[choice]]
    if policy == "compare":
        return {"whole": raw, **alternatives}, solution
    return raw, solution


def generate(e, items, settings, model, bank=None, policy="whole"):
    if bank is None:
        bank = {}
    for i, (code, q) in enumerate(items.items()):
        fmt = spec(q)
        mode = settings[fmt.kind] if isinstance(settings, dict) else settings
        ids = prompt(e, q, mode) if q else []
        fingerprint = identifier(ids)
        if fingerprint not in bank:
            bank[fingerprint] = answer(e, ids, fmt, mode, q, policy) if q else ("", [])
        raw, solution = bank[fingerprint]
        yield dict(
            code=code,
            model=model,
            raw=raw,
            kind=fmt.kind,
            mode=mode,
            policy=policy,
            prompt_tokens=len(ids),
            solution_tokens=len(solution),
            answer_chars=len(raw),
            prompt_hash=fingerprint,
            solution_hash=identifier(solution),
            question_hash=hashlib.sha256(q.encode()).hexdigest(),
        )
        if i % 12 == 11:
            gc.collect()
            mx.clear_cache()


def saved(items, base):
    cfg = json.loads((OUT / "block_selection.json").read_text())
    path = OUT / "worked.safetensors"
    if not base and digest(path) != cfg["checkpoint"]:
        raise ValueError("Adapter checksum mismatch")
    yield from generate(
        load(None if base else path),
        items,
        cfg["modes"],
        "base" if base else "adapted",
        policy=cfg["policy"],
    )
