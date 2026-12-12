"""Verify prompts, held-out keys, deterministic selection and per-item scoring."""

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd
from check import read, verify_papers
from corpus import assemble, validation
from decoder import ALPHABET, DRAFT, END, LIMIT, infer, prepare
from extract import parse
from grade import grade, valid
from resources import OUT, REVISION, ROOT, paper
from safetensors.numpy import load_file


def ngrams(text):
    tokens = re.findall(r"[а-яёa-z0-9]+", text.lower())
    return set(zip(*(tokens[k:] for k in range(4))))


def overlap(rows, tasks):
    checks = []
    for i, r in enumerate(rows):
        a = ngrams(r["question"])

        def jaccard(b):
            return len(a & b) / max(1, len(a | b))

        idx = max(tasks, key=lambda name: jaccard(tasks[name]))
        checks.append(dict(item=i, split=r["split"], reference=idx, jaccard=jaccard(tasks[idx])))
    return pd.DataFrame(checks)


def check(papers=False):
    data = assemble()
    assert data == json.loads((ROOT / "data/chemistry.json").read_text())
    known = {hashlib.sha256(r["question"].encode()).hexdigest() for r in data}
    assert len(known) == 362
    for r in data:
        spec = infer(prepare(r["question"]))
        prefix = ""
        for digit in r["key"]:
            assert ALPHABET.index(digit) in spec.allowed(prefix)
            prefix += digit
        assert not spec.allowed(prefix) or END in spec.allowed(prefix)
    val = validation()
    base = read(OUT / "chemistry_baselines.csv")
    matching = read(OUT / "chemistry_matching.csv")
    assert len(base) == 90 and len(matching) == 20
    assert (base[base["mode"] == "draft"].draft_tokens <= DRAFT).all()
    grouped = base.groupby("mode")[["score", "full"]].sum()
    mode = max(["direct", "draft"], key=lambda name: tuple(grouped.loc[name]))
    choice = matching.groupby("by_row")[["score", "full"]].sum()
    chosen = tuple(choice.loc[True]) > tuple(choice.loc[False])
    baseline = base[base["mode"] == mode].set_index("item")
    for r in matching[~matching.by_row].itertuples():
        assert baseline.loc[r.item, "raw"] == r.raw
    all_val = [base, matching]
    for name in ["sequence", "chemistry"]:
        history = read(OUT / (name + "_history.csv")).set_index("epoch")
        table = read(OUT / (name + "_validation.csv"))
        all_val.append(table)
        cfg = json.loads((OUT / (name + "_selection.json")).read_text())
        assert cfg["revision"] == REVISION and cfg["mode"] == mode
        assert cfg["by_row"] == (chosen and name == "chemistry")
        assert len(table) == 90 and set(table.epoch) == {1, 3, 6}
        values = table.groupby("epoch")[["score", "full"]].sum()
        pick = max(values.index, key=lambda i: (*values.loc[i], -history.loc[i, "valid"]))
        assert pick == cfg["epoch"] and values.loc[pick].tolist() == cfg["validation"]
        w = load_file(OUT / (name + ".safetensors"))
        assert w["A"].shape == (6144, 16) and w["B"].shape == (16, 2048)
        assert all(np.isfinite(v).all() and np.linalg.norm(v) > 0 for v in w.values())
        assert (history.parameters == sum(v.size for v in w.values())).all()
    for part in all_val:
        for record in part.itertuples():
            r = val[record.item]
            assert record.key == r["key"]
            assert record.score == grade(record.raw, r["key"], r["maximum"], r["order"])
            assert record.full == int(record.score == r["maximum"])
    a = read(OUT / "chemistry_answers.csv")
    raw = read(OUT / "chemistry_outputs.csv")
    key = read(ROOT / "config/test.csv")
    old = read(OUT / "answers.csv")
    assert len(a) == len(raw) == 134 and not known.intersection(a.question_hash)
    ids = ["year", "code", "model"]
    assert not raw.duplicated(ids).any()
    assert set(a.model) == {"base", "adapted"}
    for column in ["question_hash", "context_hash", "draft_tokens", "kind"]:
        assert a.groupby(["year", "code"])[column].nunique().eq(1).all()
    assert (a.draft_tokens <= DRAFT).all() and (a.tokens <= LIMIT).all()
    pd.testing.assert_frame_equal(
        a[raw.columns].sort_values(ids).reset_index(drop=True),
        raw.sort_values(ids).reset_index(drop=True),
    )
    for k in ["year", "code", "model", "key", "order", "maximum", "question_hash"]:
        assert old[k].equals(a[k])
    for r in a.itertuples():
        answer = r.raw.strip()
        correct = answer == r.key if r.order == "fixed" else sorted(r.key) == sorted(answer)
        partial = (
            r.maximum == 2
            and len(answer) == len(r.key)
            and sum(x != y for x, y in zip(answer, r.key)) == 1
        )
        assert r.valid == valid(r.raw)
        assert r.score == (r.maximum if correct else int(partial and r.valid))
        assert r.full == int(correct)
    for row in read(OUT / "chemistry_scores.csv").itertuples():
        subset = a[(a.year == row.year) & (a.model == row.model)]
        if row.scope == "first":
            subset = subset[~subset.code.str.endswith(("b", "c"))]
        assert [
            len(subset),
            subset.score.sum(),
            subset.maximum.sum(),
            subset.full.sum(),
            subset.valid.sum(),
        ] == [row.count, row.points, row.maximum, row.full, row.valid]
    from comparison import comparison

    pd.testing.assert_frame_equal(comparison(), read(OUT / "chemistry_comparison.csv"))
    pilot = read(OUT / "isolated_validation.csv")
    assert len(pilot) == 40 and not pilot.duplicated(["model", "method", "item"]).any()
    for r in pilot.itertuples():
        v = val[r.item]
        assert v["kind"] == "match" and v["key"] == r.key
        assert r.score == grade(r.raw, v["key"], v["maximum"], v["order"])
        assert r.full == int(r.score == v["maximum"])
    examples = json.loads((ROOT / "data/examples.json").read_text())
    new = read(OUT / "chemistry_new.csv")
    assert len(new) == 6
    for r in new.itertuples():
        q = examples[int(r.code)]
        assert (
            q["split"] == "new"
            and hashlib.sha256(q["question"].encode()).hexdigest() == r.question_hash
        )
    if papers:
        verify_papers(a, key)
        reference = {}
        for year in [2026, 2027]:
            tasks = parse(paper(year))
            reference.update({str(year) + "-" + k: ngrams(q) for k, q in tasks.items()})
            for r in a[a.year == year].itertuples():
                q = tasks[r.code]
                spec = infer(prepare(q))
                assert r.kind == spec.kind
                for j, d in enumerate(r.raw):
                    assert ALPHABET.index(d) in spec.allowed(r.raw[:j])
        values = overlap(data, reference)
        values.to_csv(OUT / "chemistry_overlap.csv", index=False)
        print(values.groupby("split").jaccard.max())
    print("Verified author corpus, selected modes, checkpoints and all paired scores.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--papers", action="store_true")
    check(cli.parse_args().papers)
