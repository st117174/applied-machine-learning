from core import S, pd, save
import develop as d
import itertools


def extend():
    c = d.configs["damped"]
    for k, levels in dict(
        width=[16, 64, 128],
        depth=[1, 3],
        l2=[0.0, 0.001, 0.01],
        lr=[0.001, 0.01],
        activation=["tanh"],
        features=["phase", "magnitude"],
    ).items():
        for level in levels:
            d.evaluate("extra_" + k + "_" + str(level), {**c, k: level})
    for mode in ["phase", "magnitude"]:
        for b, C in itertools.product(
            [0.0, 0.5, 1.0], [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
        ):
            d.evaluate(
                f"lr-{mode}-{b}-{C}", dict(model="LR", features=mode, balance=b, C=C)
            )
        for b, steps, leaves in itertools.product([0.0, 0.5], [40, 100], [5, 15]):
            d.evaluate(
                f"tree-{mode}-{b}-{steps}-{leaves}",
                dict(
                    model="HGB",
                    features=mode,
                    balance=b,
                    leaves=leaves,
                    l2=0.1,
                    steps=steps,
                ),
            )
    d.dump()


def choose():
    table = pd.DataFrame(d.ranking)
    winners = {}
    challengers = {}
    for model in ["LR", "LRX", "HGB", "MLP"]:
        sub = table[table.model == ("LR" if model == "LRX" else model)]
        if model == "LR":
            sub = sub[sub.features == "raw"]
        if model == "LRX":
            sub = sub[sub.features != "raw"]
        pool = list(sub.nlargest(2, "ap").config)
        if model == "MLP":
            pool.extend(
                [sub[sub.features == "raw"].nlargest(1, "ap").config.iloc[0], "damped"]
            )
        race = {}
        for tag in dict.fromkeys(pool):
            race[tag] = d.evaluate("race_" + tag, d.configs[tag], S)
        winners[model] = max(race, key=race.get)
        challengers[model] = race
    save("selection.json", dict(winners=winners, race=challengers))
    d.dump()
