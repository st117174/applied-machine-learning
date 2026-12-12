"""Audit keys, model outputs and scores independently of training."""

import argparse, hashlib, json
import pandas as pd
import numpy as np
from safetensors.numpy import load_file
import pdfplumber
from examples import make
from resources import ROOT, OUT, paper, REVISION
from extract import parse
from grade import grade, valid


def verify_papers(answers, test):
    for y in [2026, 2027]:
        path = paper(y)
        questions = parse(path)
        # Read the scoring table separately, after closing the question parser.
        with pdfplumber.open(path) as doc:
            p = doc.pages[12]
            text = p.crop((0, 276, p.width / 2, 478)).extract_text()
        expected = {}
        for s in text.splitlines():
            values = s.split()
            if len(values) >= 4 and values[0].isdigit() and values[2].isdigit():
                expected[int(values[0])] = [values[1]]
                expected[int(values[2])] = values[3:]
        assert len(expected) == 28
        for n, keys in expected.items():
            assert test.query("year==@y & number==@n").key.tolist() == keys
        for r in answers[answers.year == y].itertuples():
            q = questions.get(r.code, "")
            assert hashlib.sha256(q.encode()).hexdigest() == r.question_hash
            assert "оцениван" not in q and "end_page" not in q and "Правильный ответ" not in q
        assert "1)" in questions["2"] and "9 " in questions["5"] and "35,5" in questions["27"]
        assert "pH" in questions["21"] and "→" in questions["9"]
        print("Verified paper", y, "including all printed keys and input hashes.")


def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={"raw": str, "key": str, "code": str})


def main(papers):
    test = read(ROOT / "config/test.csv")
    data = json.loads((ROOT / "data/examples.json").read_text())
    assert data == make()
    assert [sum(r["split"] == k for r in data) for k in ["train", "valid", "new"]] == [96, 18, 3]
    assert grade("21", "12", 1, "any") == 1 and grade("21", "12") == 0
    assert [
        grade(x, "1234", 2) for x in ["1234", "1235", "1245", "12345", "123", "1234 words"]
    ] == [2, 1, 0, 0, 0, 0]
    assert grade("3\n\n3", "3") == 0
    a = read(OUT / "answers.csv")
    b = read(OUT / "scores.csv")
    assert set(a.model) == {"base", "adapted"} and len(a) == 134
    assert (a.groupby(["year", "code"]).question_hash.nunique() == 1).all()
    for model, d in a.groupby("model"):
        assert (
            d[["year", "code", "key", "maximum"]]
            .reset_index(drop=True)
            .equals(
                test[test.maximum > 0][["year", "code", "key", "maximum"]].reset_index(drop=True)
            )
        )
    for r in a.itertuples():
        assert r.score == grade(r.raw, r.key, r.maximum, r.order)
        assert r.valid == valid(r.raw) and r.full == (r.score == r.maximum)
    for r in b.itertuples():
        rows = a[(a.year == r.year) & (a.model == r.model)]
        if r.scope == "first":
            rows = rows[~rows.code.str.endswith(("b", "c"))]
        assert [len(rows), sum(rows.score), sum(rows.maximum), sum(rows.full), sum(rows.valid)] == [
            r.count,
            r.points,
            r.maximum,
            r.full,
            r.valid,
        ]
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["revision"] == REVISION
    val = read(OUT / "validation.csv")
    assert all(
        grade(r.raw, r.key) == r.score and data[r.index]["key"] == r.key for r in val.itertuples()
    )
    scores = val.groupby(["version", "epoch"])[["score", "valid"]].sum()
    assert (
        selection["version"]
        == max((tuple(row), v) for (v, k), row in scores.iterrows() if k == 0)[1]
    )
    assert (
        selection["epoch"]
        == -max((tuple(row), -k) for (_, k), row in scores.iterrows() if k > 0)[1]
    )
    w = load_file(OUT / "adapter.safetensors")
    assert w["A"].shape == (2048, 8) and w["B"].shape == (8, 12)
    assert all(np.isfinite(a).all() and np.linalg.norm(a) > 0 for a in w.values())
    for r in read(OUT / "new.csv").itertuples():
        d = data[int(r.code)]
        assert (
            d["split"] == "new"
            and hashlib.sha256(d["question"].encode()).hexdigest() == r.question_hash
        )
    if papers:
        verify_papers(a, test)
    print("Verified paired scoring, split manifest, validation selection and adapter dimensions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--papers", action="store_true")
    main(parser.parse_args().papers)
