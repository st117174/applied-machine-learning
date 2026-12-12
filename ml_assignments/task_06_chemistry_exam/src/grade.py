"""Strict short-answer scoring independent of model generation."""

import re


def grade(raw, key, maximum=1, order="fixed"):
    answer = raw.strip()
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)?", answer):
        return 0
    if order == "any":
        return int(sorted(answer) == sorted(key))
    if answer == key:
        return maximum
    if maximum == 2 and len(answer) == len(key) and sum(x != y for x, y in zip(answer, key)) == 1:
        return 1
    return 0


def valid(raw):
    return int(bool(re.fullmatch(r"[0-9]+(?:,[0-9]+)?", raw.strip())))
