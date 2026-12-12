"""Descriptive control after inference. No weights, fitting or prompt selection."""

from itertools import combinations, permutations, product
from math import comb, perm

import pandas as pd

from decoder import ALPHABET, END, Format
from grade import grade
from study_input import ANSWER, spec


def reachable(form, raw):
    for j, char in enumerate(raw):
        if ALPHABET.index(char) not in form.allowed(raw[:j]):
            return False
    last = form.allowed(raw)
    return len(raw) <= ANSWER and (not last or END in last or len(raw) == ANSWER)


def space(form, maximum):
    """Number of distinct choices and total marks across the entire space."""
    n, k = form.count, form.size
    if form.kind == "number":
        return 0, 0
    if form.kind in ("xy", "table"):
        return n**k, maximum + int(maximum == 2) * k * (n - 1)
    assert maximum == 1
    if form.kind == "pick":
        return comb(n, k), 1
    if form.kind == "order":
        return perm(n, k), 1
    assert form.kind == "many"
    return 2**n - 1, 1


def records(answers, texts):
    rows = []
    for r in answers[answers.model == "adapted"].itertuples():
        form = spec(texts[r.year][r.code])
        key = "".join(sorted(r.key)) if r.order == "any" else r.key
        assert reachable(form, key), (r.year, r.code, key, form)
        count, marks = space(form, r.maximum)
        rows.append(
            dict(
                year=r.year,
                code=r.code,
                kind=form.kind,
                options=form.count,
                size=form.size,
                alternatives=count,
                expected_full=(1 / count if count else 0),
                expected_marks=(marks / count if count else 0),
            )
        )
    return pd.DataFrame(rows)


def enumerate_choices(f):
    digits = "123456789"[: f.count]
    if f.kind == "many":
        for size in range(1, f.count + 1):
            yield from combinations(digits, size)
    elif f.kind == "pick":
        yield from combinations(digits, f.size)
    elif f.kind == "order":
        yield from permutations(digits, f.size)
    else:
        yield from product(digits, repeat=f.size)


def verify(answers, control):
    """Verify the exact expectation by direct enumeration for each format and key."""
    t = answers[answers.model == "adapted"].merge(
        control, on=["year", "code", "kind"], validate="one_to_one"
    )
    assert len(t) == len(control) == 255
    for r in t.itertuples():
        f = Format(r.kind, r.size, r.options)
        key = "".join(sorted(r.key)) if r.order == "any" else r.key
        assert reachable(f, key)
        if f.kind == "number":
            assert r.alternatives == r.expected_full == r.expected_marks == 0
            continue
        scores = [grade("".join(c), r.key, r.maximum, r.order) for c in enumerate_choices(f)]
        assert len(scores) == r.alternatives
        assert abs(sum(scores) / len(scores) - r.expected_marks) < 1e-12
        assert abs(scores.count(r.maximum) / len(scores) - r.expected_full) < 1e-12
