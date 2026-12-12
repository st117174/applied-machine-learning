"""Paired inference from full PDFs, followed by a separate scoring pass."""

import json
from time import perf_counter

import pandas as pd

from decoder import Solver, generate, load_delta
from extract import parse
from language import Chemistry
from resources import OUT, paper
from solve import new_questions


def run():
    config = json.loads((OUT / "chemistry_selection.json").read_text())
    e = Solver(Chemistry())
    models = {"base": None, "adapted": load_delta()}
    output = []
    timings = []
    for year in [2026, 2027]:
        start = perf_counter()
        q = parse(paper(year))
        if year == 2026:
            q.pop("16", None)
        for answer in generate(e, q, config["mode"], models, config["by_row"]):
            output.append(dict(year=year, **answer))
            if len(output) % 10 == 0:
                print(
                    year, len(output), "answers", round(perf_counter() - start, 1), "s", flush=True
                )
        timings.append(dict(year=year, seconds=perf_counter() - start))
    pd.DataFrame(output).to_csv(OUT / "chemistry_outputs.csv", index=False)
    pd.DataFrame(timings).to_csv(OUT / "chemistry_timing.csv", index=False)
    new = list(generate(e, new_questions(), config["mode"], models, config["by_row"]))
    pd.DataFrame(new).to_csv(OUT / "chemistry_new.csv", index=False)
    from evaluate import score, summary

    answers = score(pd.DataFrame(output))
    answers.to_csv(OUT / "chemistry_answers.csv", index=False)
    totals = summary(answers)
    totals.to_csv(OUT / "chemistry_scores.csv", index=False)
    print(totals, flush=True)


if __name__ == "__main__":
    run()
