"""Independent multiple-choice prompts for matching rows."""

import re

import mlx.core as mx
import numpy as np
import pandas as pd

from corpus import validation
from decoder import Solver, infer, load_delta, prepare
from grade import grade
from language import Chemistry
from resources import OUT


def split_table(q):
    text = prepare(q)
    if infer(text).kind != "table":
        return None
    if "ячейк" in text:
        text = re.sub(r"^([1-9]) ", r"\1) ", text, flags=re.M)
    end = re.split(r"\n(?:Запишите|А Б В)", text)[0]
    m = re.search(r"(?:^|\s)А\)", end)
    if not m:
        return None
    heading = end[: m.start()].strip()
    parts = re.split(r"(?:^|[\s|])([АБВГ1-9])\)\s*", end[m.start() :])
    values = dict(zip(parts[1::2], [x.strip(" \n;|.") for x in parts[2::2]]))
    form = infer(prepare(q))
    letters = "АБВГ"[: form.size]
    options = [str(i + 1) for i in range(form.count)]
    if not all(values.get(i) for i in list(letters) + options):
        return None
    return heading, [values[a] for a in letters], [values[i] for i in options]


def row_scores(solver, table, nets):
    head, left, options = table
    n = len(options)
    responses = {name: {1: "", n: ""} for name in nets}
    for subj in left:
        scores = {name: [] for name in nets}
        for offset in range(n):
            numbered = options[offset:] + options[:offset]
            msg = (
                "Задание по химии. Для одной позиции выберите один правильный вариант из списка.\n"
                + head
                + "\nПозиция: "
                + subj
                + "\nВарианты ответа:\n"
                + "\n".join(f"{i + 1}) {x}" for i, x in enumerate(numbered))
                + "\nДайте только номер правильного варианта."
            )
            text = solver.e.template.render(
                messages=[dict(role="user", content=msg)],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = solver.e.encode(text + "Ответ: ")
            h, v = solver.states(ids, -1, solver.e.model.make_cache())
            for name, net in nets.items():
                logits = solver.scores(h, v, net)[0, 1 : n + 1]
                scores[name].append(np.roll(np.asarray(logits), offset))
        for name in nets:
            for size in (1, n):
                responses[name][size] += str(1 + np.argmax(np.mean(scores[name][:size], axis=0)))
    return {name: (answers[1], answers[n]) for name, answers in responses.items()}


def pilot():
    solver = Solver(Chemistry())
    nets = {"base": None, "adapted": load_delta()}
    output = []
    for i, r in enumerate(validation()):
        if r["kind"] != "match":
            continue
        results = row_scores(solver, split_table(r["question"]), nets)
        for k, answers in results.items():
            for method, answer in zip(["single", "rotate"], answers):
                score = grade(answer, r["key"], r["maximum"], r["order"])
                output.append(
                    dict(
                        item=i,
                        model=k,
                        method=method,
                        raw=answer,
                        key=r["key"],
                        score=score,
                        full=int(score == r["maximum"]),
                    )
                )
        print(i, flush=True)
        mx.clear_cache()
    result = pd.DataFrame(output)
    result.to_csv(OUT / "isolated_validation.csv", index=False)
    print(result.groupby(["model", "method"])[["score", "full"]].sum())


if __name__ == "__main__":
    pilot()
