"""Paired changes on the full roster, first variants and exact-text groups."""

import pandas as pd

from check import read
from resources import OUT


def comparison():
    initial = read(OUT / "answers.csv")
    revised = read(OUT / "chemistry_answers.csv")
    columns = ["year", "code", "question_hash", "maximum", "key"]

    def responses(frame, model):
        x = frame[frame.model == model]
        if x.question_hash.eq("").any():
            x = x.copy()
            mask = x.question_hash == ""
            x.loc[mask, "question_hash"] = x.year[mask].astype(str) + "-" + x.code[mask]
        return x.set_index(columns)[["raw", "score", "full"]]

    rows = []
    for label, a, b in [
        ("procedure", responses(initial, "adapted"), responses(revised, "adapted")),
        ("adapter", responses(revised, "base"), responses(revised, "adapted")),
    ]:
        contacts = a.join(b, lsuffix="_old", rsuffix="_new", validate="one_to_one").reset_index()
        assert len(contacts) == 67
        for scope, v in [
            ("all", contacts),
            ("first", contacts[~contacts.code.str.endswith(("b", "c"))]),
            ("distinct", contacts.drop_duplicates("question_hash")),
        ]:
            rows.append(
                dict(
                    comparison=label,
                    scope=scope,
                    items=len(v),
                    maximum=v.maximum.sum(),
                    old_points=v.score_old.sum(),
                    new_points=v.score_new.sum(),
                    old_full=v.full_old.sum(),
                    new_full=v.full_new.sum(),
                    new_partial=((v.full_new == 0) & (v.score_new > 0)).sum(),
                    changed=(v.raw_old != v.raw_new).sum(),
                    gained=(v.score_new > v.score_old).sum(),
                    lost=(v.score_new < v.score_old).sum(),
                    retained=((v.full_new == 1) & (v.full_old == 1)).sum(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    comparison().to_csv(OUT / "chemistry_comparison.csv", index=False)
