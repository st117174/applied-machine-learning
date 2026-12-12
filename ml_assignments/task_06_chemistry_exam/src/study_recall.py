"""Compare exact answers on samples matched by response format."""

import random
from collections import Counter

import pandas as pd

from grade import grade
from practice import compose
from resources import OUT
from study_input import spec
from worked import saved


def sample():
    rng = random.Random(6801)
    data = compose()
    training = [r for r in data if r["split"] == "train"]
    quotas = Counter(spec(r["question"]).kind for r in data if r["split"] == "valid")
    ids = []
    for group, n in sorted(quotas.items()):
        pool = [i for i, r in enumerate(training) if spec(r["question"]).kind == group]
        ids.extend(rng.sample(pool, n))
    return {str(i): training[i] for i in ids}


def run():
    data = sample()
    output = []
    for row in saved({i: r["question"] for i, r in data.items()}, False):
        ex = data[row["code"]]
        score = grade(row["raw"], ex["key"], ex["maximum"], ex["order"])
        output.append(
            dict(
                **row,
                key=ex["key"],
                score=score,
                maximum=ex["maximum"],
                full=int(score == ex["maximum"]),
            )
        )
    df = pd.DataFrame(output)
    print("Sample of training exercises", len(df), df.full.sum())
    print(df.groupby("kind").full.agg(["sum", "count"]))
    df.to_csv(OUT / "block_recall.csv", index=False)


if __name__ == "__main__":
    run()
