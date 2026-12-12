"""Independent verification of documents, split boundaries, scores and saved parameters."""

import argparse
import hashlib
import json
import re
from collections import Counter

import numpy as np
import pandas as pd
import pdfplumber
from safetensors.numpy import load_file

from choice_control import records, verify
from decoder import ALPHABET, END
from evaluate import summary
from grade import grade
from practice import compose
from reference import ATOMS, MOLECULES
from resources import OUT, PRACTICE, REVISION, ROOT, digest
from study_exam import documents, questions
from study_formats import evaluate
from study_input import ANSWER, MODES, THOUGHT, identifier, prompt, spec
from study_recall import sample
from study_rows import choose
from study_score import read_table, repeat_analysis, roster, score, totals
from study_validation import optimum
from verify_extension import ngrams, overlap
from worked import POLICIES


def key_table(doc, code):
    if code in ("2022", "2023"):
        parts = [(11, 1), (12, 0)]
    elif code == "2024":
        parts = [(11, 1)]
    elif code in PRACTICE:
        parts = [(8, 0)]
    else:
        parts = [(12, 0)]
    result = {}
    for i, j in parts:
        page = doc.pages[i]
        mid = page.width / 2
        text = page.crop((j * mid, 30, (j + 1) * mid, page.height - 25)).extract_text()
        assert "Правильный" in text
        for line in text.splitlines():
            if not re.fullmatch(r"\d+ [0-9 ,/]+", line):
                continue
            entries = line.replace("/", " ").split()
            if len(parts) == 2:
                result[int(entries[0])] = entries[1:]
            else:
                assert len(entries) >= 4
                result[int(entries[0])] = entries[1:2]
                result[int(entries[2])] = entries[3:]
    assert sorted(result) == list(range(1, 29)), (code, result)
    return result


def legal(q, raw):
    f = spec(q)
    for j, d in enumerate(raw):
        assert ALPHABET.index(d) in f.allowed(raw[:j]), (f, raw)
    assert len(raw) <= ANSWER
    assert not f.allowed(raw) or END in f.allowed(raw) or len(raw) == ANSWER, (f, raw)


def audit_inputs(texts):
    dataset = roster()
    grams = {}
    for year, path in documents():
        items = questions(path)
        texts[year] = items
        with pdfplumber.open(path) as doc:
            keys = key_table(doc, year)
        part = dataset[dataset.year == year]
        for n in range(1, 29):
            assert part[part.number == n].key.tolist() == keys[n], (year, n, keys[n])
        assert set(part[part.maximum > 0].code) == set(items), (year, list(items))
        assert all("1)" in items[k] and "5)" in items[k] for k in ("1", "2", "3"))
        assert "9 " in items["5"] and "pH" in items["21"] and "35,5" in items["27"]
        assert "→" in items["9"] and "→" in items["23"]
        assert not any(
            re.search(r"правильный ответ|оцениван|часть\s*2|\(cid:|[\ue000-\uf8ff]", q, re.I)
            for q in items.values()
        )
        if year == "2025":
            assert "NH4Cl" in items["9"] and "NH3" in items["9"]
        if year == "K1":
            assert "Fe(NO3)3" in items["9"] and "HNO3" in items["9"]
        if year == "K5":
            assert "H2O" in items["16"] and "HCl" in items["16"]
        for code, q in items.items():
            grams[year + "-" + code] = ngrams(q)
        print(year, len(items), "questions. Printed keys and essential fields verified.")
    comparisons = overlap(compose(), grams)
    assert comparisons.jaccard.max() < 0.20
    print("Maximum word 4-gram overlap", comparisons.groupby("split").jaccard.max().to_dict())
    return comparisons


def data_tests():
    dataset = compose()
    assert dataset == json.loads((ROOT / "data/practice.json").read_text())
    assert (
        digest(ROOT / "data/atoms.csv")
        == "2b1e983a3d6a3e1c6d1c25c043014488a5b336cddb8cd2846d5762ae9baa90e8"
    )
    assert len(ATOMS) == 56 and len(MOLECULES) == 96
    assert ATOMS["Cr"]["неспаренных"] == 6 and ATOMS["Cr"]["неспаренных снаружи"] == 1
    assert ATOMS["Ne"]["s"] == 4 and ATOMS["Se"]["p"] == 16
    assert Counter(r["split"] for r in dataset) == {"train": 1184, "valid": 54}
    by_options = {}
    for r in dataset:
        bits = re.split(r"(?:^|\s)(?:[АБВГ]|\d)\)\s*", r["question"])
        signature = (bits[0], tuple(sorted(bits[1:])))
        assert by_options.setdefault(signature, r["split"]) == r["split"]
        legal(r["question"], r["key"])
        assert r["basis"] and r["maximum"] in (1, 2)
    a = roster()
    assert len(a[a.maximum > 0]) == 255 and a.maximum.sum() == 325
    assert not a.duplicated(["year", "code"]).any()
    assert ((a.maximum == 0) == (a.reason != "")).all()
    for r in a.itertuples():
        skip = r.number > 28 or (r.number == 16 and r.year in ["2025", "2026"])
        assert r.maximum == (0 if skip else 1 + int(r.number in [6, 7, 8, 14, 15, 22, 23, 24]))
        if not skip:
            any_order = r.number in [1, 3, 4, 11, 12, 13, 18] or (
                r.number == 17 and r.year in ["2022", "2023", "2024"]
            )
            assert r.order == ("any" if any_order else "fixed")
    return [r for r in dataset if r["split"] == "valid"]


def compare_frames(x, y):
    pd.testing.assert_frame_equal(
        x.reset_index(drop=True),
        y.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def check_training_path(engine, weights):
    """Compare the training split with an ordinary forward pass on four exercises."""
    import mlx.core as mx

    from block_adapter import attach, back, front
    from study_input import supervision

    attach(engine, weights)
    data = [d for d in compose() if d["split"] == "train"]
    records = [supervision(engine, data[i], i) for i in (0, 332, 780, 1183)]
    length = max(len(x) + len(y) - 1 for x, y, _ in records)
    padded = np.full((len(records), length), engine.eos[0], dtype=np.int32)
    for i, (x, y, w) in enumerate(records):
        assert len(y) == len(w)
        padded[i, : len(x) + len(y) - 1] = x + y[:-1]
    ids = mx.array(padded)
    model = engine.model.model
    full = model(ids)
    split = back(model, front(model, ids))
    difference = mx.max(mx.abs(full - split)).item()
    assert difference <= 0.001, difference
    print("Maximum hidden state difference for the split forward pass:", difference)


def run(papers=False, inputs=False):
    val = data_tests()
    texts = {}
    if papers or inputs:
        comparisons = audit_inputs(texts)
    if inputs:
        return

    def read(name):
        return read_table(OUT / f"block_{name}.csv")

    history = read("history")
    assert history.epoch.tolist() == [1, 2, 3]
    assert history.training_seconds.is_monotonic_increasing and np.isfinite(history.mean_loss).all()
    assert history.data.eq(digest(ROOT / "data/practice.json")).all()
    assert history.revision.eq(REVISION).all() and history.examples.eq(1184).all()
    v = read("validation")
    assert len(v) == len(val) * 4 * len(MODES)
    assert not v.duplicated(["code", "epoch", "mode"]).any() and set(v["mode"]) == set(MODES)
    assert set(v.epoch) == {0, 1, 2, 3}
    for r in v.itertuples():
        ex = val[int(r.code)]
        assert ex["key"] == r.key and ex["maximum"] == r.maximum
        assert r.question_hash == hashlib.sha256(ex["question"].encode()).hexdigest()
        assert r.model == ("base" if r.epoch == 0 else "adapted")
        assert r.score == grade(r.raw, r.key, r.maximum, ex["order"])
        assert r.full == int(r.score == r.maximum)
        legal(ex["question"], r.raw)
    assert (v.groupby(["code", "mode"]).prompt_hash.nunique() == 1).all()
    cfg = json.loads((OUT / "block_selection.json").read_text())
    assert cfg["revision"] == REVISION
    base, best = optimum(v)
    assert best == (cfg["epoch"], cfg["mode"]) and base[1] == cfg["base_validation_mode"]
    assert cfg["max_explanation"] == THOUGHT and cfg["max_answer"] == ANSWER
    weights = OUT / "worked.safetensors"
    assert (
        digest(weights)
        == cfg["checkpoint"]
        == history.set_index("epoch").loc[best[0], "checkpoint"]
    )
    tensors = load_file(weights)
    assert len(tensors) == 20 and sum(v.size for v in tensors.values()) == 1548288
    for k, tensor in tensors.items():
        assert k.startswith(
            ("model.layers.22.mlp.", "model.layers.23.mlp.", "model.layers.23.self_attn.")
        )
        assert tensor.shape[1 if k.endswith(".a") else 0] == 24
        assert np.isfinite(tensor).all() and np.count_nonzero(tensor) > 0
    rows = read("rows")
    assert len(rows) == 108 and set(rows.policy) == set(POLICIES) and cfg["policy"] == choose(rows)
    assert not rows.duplicated(["model", "policy", "code"]).any()
    assert rows.groupby(["model", "code"]).solution_hash.nunique().max() == 1
    for r in rows.itertuples():
        ex = val[int(r.code)]
        assert ex["kind"] == "match" and ex["key"] == r.key and ex["maximum"] == r.maximum
        assert r.score == grade(r.raw, r.key, r.maximum, ex["order"]) and r.full == int(
            r.score == r.maximum
        )
        if r.policy == "whole":
            old = v[
                (v.code == r.code)
                & (v["mode"] == cfg["mode"])
                & (v.epoch == (0 if r.model == "base" else cfg["epoch"]))
            ].iloc[0]
            assert old.raw == r.raw and old.solution_hash == r.solution_hash
        legal(ex["question"], r.raw)
    recall = read("recall")
    sample_rows = sample()
    assert len(recall) == 54 and list(recall.code) == list(sample_rows)
    assert Counter(recall.kind) == Counter(spec(r["question"]).kind for r in val)
    for r in recall.itertuples():
        d = sample_rows[r.code]
        assert d["split"] == "train" and d["key"] == r.key
        assert r.question_hash == hashlib.sha256(d["question"].encode()).hexdigest()
        assert r.score == grade(r.raw, d["key"], d["maximum"], d["order"]) and r.full == int(
            r.score == d["maximum"]
        )
    diag = pd.read_csv(
        OUT / "block_diagnostic.csv",
        dtype={"code": str, "generated": str, "provided": str, "key": str},
        keep_default_na=False,
    )
    assert diag.code.tolist() == list(sample_rows)
    for r in diag.itertuples():
        d = sample_rows[r.code]
        assert d["split"] == "train" and r.key == d["key"]
        for field in ("provided", "generated"):
            value = getattr(r, field)
            assert getattr(r, field + "_full") == int(
                grade(value, d["key"], d["maximum"], d["order"]) == d["maximum"]
            )
            legal(d["question"], value)
    verbal = read("verbal")
    assert len(verbal) == 54 and not verbal.duplicated(["split", "model", "code"]).any()
    assert verbal.groupby(["split", "code"]).prompt_hash.nunique().max() == 1
    for r in verbal.itertuples():
        d = val[int(r.code)] if r.split == "valid" else sample_rows[r.code]
        assert d["kind"] == "match" and r.key == d["key"]
        assert r.score == grade(r.raw, d["key"], d["maximum"], d["order"])
        assert r.full == int(r.score == d["maximum"]) and r.tokens <= 112
        legal(d["question"], r.raw)
    new = read("new")
    examples = json.loads((ROOT / "data/examples.json").read_text())
    assert len(new) == 6
    for r in new.itertuples():
        d = examples[int(r.code)]
        assert (
            d["split"] == "new"
            and hashlib.sha256(d["question"].encode()).hexdigest() == r.question_hash
        )
        legal(d["question"], r.raw)
    out = read("outputs")
    assert out.policy.eq(cfg["policy"]).all()
    modes, folds = evaluate(v, cfg["epoch"], cfg["mode"])
    assert modes == cfg["modes"]
    compare_frames(folds, read("formats"))
    assert out["mode"].eq(out.kind.map(modes)).all()
    assert out.question_hash.nunique() == 196
    assert len(out) == 510 and set(out.model) == {"base", "adapted"}
    assert (out.groupby(["year", "code"]).prompt_hash.nunique() == 1).all()
    assert (out.groupby(["year", "code"]).question_hash.nunique() == 1).all()
    assert (out.groupby(["model", "prompt_hash"]).raw.nunique() == 1).all()
    for frame in [v, out, read("new")]:
        assert frame.solution_tokens.between(0, THOUGHT).all()
        assert (frame.answer_chars == frame.raw.str.len()).all()
        assert frame.answer_chars.between(0, ANSWER).all()
    info = read("repeats")
    assert len(info) == 255 and info.distinct.sum() == 194
    a = score(out).merge(info, on=["year", "code"], how="left", validate="many_to_one")
    assert a.distinct.notna().all() and a.groupby("representative").key.nunique().max() == 1
    compare_frames(a, read("answers"))
    verify(a, read("control"))
    compare_frames(summary(a), read("scores"))
    compare_frames(totals(a), read("comparison"))
    if papers:
        from language import Chemistry

        engine = Chemistry()
        for r in out.itertuples():
            q = texts[r.year][r.code]
            assert hashlib.sha256(q.encode()).hexdigest() == r.question_hash
            assert spec(q).kind == r.kind
            assert identifier(prompt(engine, q, r.mode)) == r.prompt_hash
            legal(q, r.raw)
        check_training_path(engine, weights)
        compare_frames(records(a, texts), read("control"))
        compare_frames(repeat_analysis(texts), info)
        compare_frames(comparisons, read("overlap"))
    print(
        "Verified worked solutions, model selection, 10 projections, all paired outputs and aggregate marks."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--papers", action="store_true")
    cli.add_argument("--inputs", action="store_true")
    opts = cli.parse_args()
    run(opts.papers, opts.inputs)
