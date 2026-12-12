"""Successive comparisons, with an untouched threshold calibration sample."""

import develop as d
import itertools


def compare():
    tag = max(d.ranking, key=lambda r: r["ap"])["config"]
    raw = d.configs[tag]
    print("Selected for physical comparisons", tag, flush=True)
    for mode in ["load", "gate", "speed", "mechanics", "aug", "relative", "damped"]:
        d.evaluate(mode, dict(raw, features=mode))
    win = max(d.ranking, key=lambda r: r["ap"])["config"]
    for variant in dict.fromkeys([tag, win, "damped"]):
        for b in [0.5, 1.0]:
            d.evaluate(variant + str(b), dict(d.configs[variant], balance=b))
    d.dump()
    for mode, b, C in itertools.product(
        ["raw", "aug", "damped"], [0.0, 0.5, 1.0], [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    ):
        d.evaluate(
            f"lr-{mode}-{b}-{C}", dict(model="LR", features=mode, balance=b, C=C)
        )
    for mode, b, steps, leaves, l2 in itertools.product(
        ["raw", "aug"], [0.0, 0.5, 1.0], [40, 100], [5, 15], [0.1, 3.0]
    ):
        d.evaluate(
            f"tree-{mode}-{b}-{steps}-{leaves}-{l2}",
            dict(
                model="HGB", features=mode, balance=b, leaves=leaves, l2=l2, steps=steps
            ),
        )
    d.dump()
