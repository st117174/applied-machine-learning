"""Join blind generations to the predeclared roster, including omissions."""

from time import perf_counter
import pandas as pd
from solve import generate, new_questions
from extract import parse
from language import Chemistry
from resources import paper, ROOT, OUT
from grade import grade, valid


def score(answers):
    key = pd.read_csv(ROOT / "config/test.csv", dtype={"key": str, "code": str})
    key = key[key.maximum > 0]
    table = key.merge(pd.DataFrame({"model": ["base", "adapted"]}), how="cross").merge(
        answers, on=["year", "code", "model"], how="left", validate="one_to_one"
    )
    table["raw"] = table.raw.fillna("")
    table["score"] = [grade(r.raw, r.key, r.maximum, r.order) for r in table.itertuples()]
    table["valid"] = table.raw.map(valid)
    table["full"] = (table.score == table.maximum).astype(int)
    return table


def summary(t):
    groups = []
    for mode, s in [("all", t), ("first", t[~t.code.str.endswith(("b", "c"))])]:
        v = s.groupby(["year", "model"], as_index=False).agg(
            count=("code", "size"),
            points=("score", "sum"),
            maximum=("maximum", "sum"),
            full=("full", "sum"),
            valid=("valid", "sum"),
        )
        v["scope"] = mode
        groups.append(v)
    return pd.concat(groups, ignore_index=True)


def main():
    e = Chemistry()
    rows = []
    for year in [2026, 2027]:
        questions = parse(paper(year))
        if year == 2026:
            questions.pop("16", None)
        for base in [True, False]:
            start = perf_counter()
            for item in generate(e, questions, base):
                rows.append(dict(year=year, **item))
            print(year, base, len(questions), perf_counter() - start, flush=True)
    t = score(pd.DataFrame(rows))
    t.to_csv(OUT / "answers.csv", index=False)
    s = summary(t)
    print(s.to_string(index=False))
    s.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(generate(e, new_questions())).to_csv(OUT / "new.csv", index=False)


if __name__ == "__main__":
    main()
