"""Score immutable answer sheets and quantify repeat questions across forms."""

import hashlib
import re
from difflib import SequenceMatcher

import pandas as pd

from choice_control import records
from evaluate import summary
from grade import grade, valid
from practice import compose
from reference import normalize
from resources import OUT, PRACTICE, ROOT
from study_exam import documents, questions
from verify_extension import ngrams, overlap


def read_table(path):
    return pd.read_csv(
        path,
        keep_default_na=False,
        float_precision="round_trip",
        dtype={"raw": str, "key": str, "code": str, "year": str},
    )


def roster():
    return pd.concat(
        [
            read_table(ROOT / "config" / name)
            for name in ["additional.csv", "test.csv", "practice_papers.csv"]
        ],
        ignore_index=True,
    )


def score(outputs):
    table = roster()
    key = table.loc[table.maximum > 0]
    sheet = key.merge(pd.DataFrame({"model": ["base", "adapted"]}), how="cross").merge(
        outputs, on=["year", "code", "model"], how="left", validate="one_to_one"
    )
    sheet["raw"] = sheet.raw.fillna("")
    sheet["score"] = [grade(r.raw, r.key, r.maximum, r.order) for r in sheet.itertuples()]
    sheet["full"] = (sheet.score == sheet.maximum).astype(int)
    sheet["valid"] = sheet.raw.map(valid)
    return sheet


def normalized(text):
    return re.sub(r"\s+", "", normalize(text).replace("−", "-").replace("–", "-").replace("|", ""))


def repeat_analysis(texts):
    # Prioritize the two previously evaluated papers when removing repeats.
    seen = {}
    known = {}
    info = []
    for y in ("2026", "2027", "2022", "2023", "2024", "2025", *PRACTICE):
        for code, q in texts[y].items():
            norm = normalized(q)
            tag = y + "-" + code
            first = seen.setdefault(norm, tag)
            matcher = SequenceMatcher(None, "", norm, autojunk=False)
            similarity = 0.0
            for other, x in sorted(known.items(), key=lambda pair: pair[0].split("-")[1] != code):
                matcher.set_seq1(x)
                if matcher.real_quick_ratio() > similarity and matcher.quick_ratio() > similarity:
                    similarity = max(similarity, matcher.ratio())
            info.append(
                dict(
                    year=y,
                    code=code,
                    representative=first,
                    distinct=int(first == tag),
                    normalized_hash=hashlib.sha256(norm.encode()).hexdigest(),
                    closest_previous=similarity,
                )
            )
            if y in ["2026", "2027"]:
                known[tag] = norm
    return pd.DataFrame(info)


def subsets(a):
    papers = a.year.str.isnumeric()
    previous = a.year.isin(["2026", "2027"])
    return {
        "previous": a[previous],
        "additional": a[papers & ~previous],
        "official": a[papers],
        "distinct_official": a[papers & (a.distinct == 1)],
        "new_official": a[papers & ~previous & (a.distinct == 1)],
        "new_strict": a[papers & ~previous & (a.distinct == 1) & (a.closest_previous < 0.8)],
        "practice": a[~papers],
        "all": a,
        "distinct": a[a.distinct == 1],
    }


def totals(a):
    rows = []
    for label, subset in subsets(a).items():
        left = subset[subset.model == "base"].set_index(["year", "code"])
        right = subset[subset.model == "adapted"].set_index(["year", "code"])
        change = right.score - left.score
        rows.append(
            dict(
                group=label,
                count=len(left),
                maximum=left.maximum.sum(),
                base=left.score.sum(),
                adapted=right.score.sum(),
                base_full=left.full.sum(),
                adapted_full=right.full.sum(),
                changed=(left.raw != right.raw).sum(),
                gained=change.clip(lower=0).sum(),
                lost=(-change.clip(upper=0)).sum(),
                change=change.sum(),
                partial=((right.score > 0) & (right.full == 0)).sum(),
            )
        )
    return pd.DataFrame(rows)


def main():
    outputs = read_table(OUT / "block_outputs.csv")
    texts = {k: questions(p) for k, p in documents()}
    info = repeat_analysis(texts)
    info.to_csv(OUT / "block_repeats.csv", index=False)
    allgrams = {y + "-" + n: ngrams(q) for y, t in texts.items() for n, q in t.items()}
    overlap(compose(), allgrams).to_csv(OUT / "block_overlap.csv", index=False)
    t = score(outputs).merge(info, on=["year", "code"], how="left", validate="many_to_one")
    t.to_csv(OUT / "block_answers.csv", index=False)
    records(t, texts).to_csv(OUT / "block_control.csv", index=False)
    s = summary(t)
    s.to_csv(OUT / "block_scores.csv", index=False)
    c = totals(t)
    c.to_csv(OUT / "block_comparison.csv", index=False)
    print(s.query("scope=='all'").to_string(index=False))
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
