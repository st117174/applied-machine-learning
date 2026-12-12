"""Test format-specific prompting on held-out portions of the validation set."""

import random

import pandas as pd

from study_input import MODES

GROUPS = {"number": ["number"], "ordered": ["xy", "order"], "choice": ["pick", "many"]}


def setting(frame):
    totals = frame.groupby("mode")[["score", "full"]].sum()
    return max(MODES, key=lambda m: tuple(totals.loc[m]))


def evaluate(valid, epoch, default):
    rng = random.Random(6820)
    data = valid.loc[valid.epoch == epoch].copy()
    data["code"] = data["code"].astype(int)
    rules = {"table": default}
    records = []
    for group, kinds in GROUPS.items():
        subset = data[data.kind.isin(kinds)]
        ids = sorted(set(subset.code))
        rng.shuffle(ids)
        chosen = setting(subset)
        rules.update(dict.fromkeys(kinds, chosen))
        for fold in range(3):
            held = ids[fold::3]
            train = subset[~subset.code.isin(held)]
            out = setting(train)
            for i in held:
                items = subset[subset.code == i].set_index("mode")
                records.append(
                    dict(
                        code=str(i),
                        group=group,
                        fold=fold,
                        common=default,
                        held_mode=out,
                        chosen=chosen,
                        common_score=items.loc[default, "score"],
                        held_score=items.loc[out, "score"],
                        chosen_score=items.loc[chosen, "score"],
                    )
                )
    checks = pd.DataFrame(records)
    baseline = checks.common_score.sum()
    if min(checks.held_score.sum(), checks.chosen_score.sum()) <= baseline:
        rules = dict.fromkeys(rules, default)
    return rules, checks
