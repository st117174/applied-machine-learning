"""One-factor study, paired initialisations and two held-out cycle sets."""

import json
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    auc,
)
from dataset import OUT, dataset, features
from network import fit, controls


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def dump(name, d):
    (OUT / (name + ".json")).write_text(json.dumps(d, indent=2) + "\n")


def assess(y, blocks, df, pred, prefix=""):
    metrics, thresholds = [], []
    for name, p in pred.items():
        v = blocks["valid"]
        fp, tp, t = roc_curve(y[v], p[v], drop_intermediate=False)
        idx = np.where(fp <= 0.05)[0]
        cut = t[idx[np.argmax(tp[idx])]]
        if not np.isfinite(cut):
            cut = np.nextafter(float(p[v].max()), np.inf)
        for part, ids in blocks.items():
            a, s = y[ids], p[ids]
            f, r, h = roc_curve(a, s, drop_intermediate=False)
            thresholds.extend(
                dict(model=name, part=part, cut=c, fpr=i, tpr=j, fp=round(i * sum(1 - a)))
                for c, i, j in zip(h, f, r)
            )
            pr, re, _ = precision_recall_curve(a, s)
            b = s >= cut
            tn, fpn, fn, tpn = confusion_matrix(a, b).ravel()
            metrics.append(
                dict(
                    model=name,
                    part=part,
                    cut=cut,
                    tn=tn,
                    fp=fpn,
                    fn=fn,
                    tp=tpn,
                    fpr=fpn / (fpn + tn),
                    recall=tpn / (fn + tpn),
                    fpcycles=df.cycle.iloc[ids[b & (a == 0)]].nunique(),
                    balanced=balanced_accuracy_score(a, b),
                    macro=f1_score(a, b, average="macro"),
                    roc=roc_auc_score(a, s),
                    pr=auc(re, pr),
                    ap=average_precision_score(a, s),
                )
            )
    save(prefix+"thresholds", thresholds)
    save(prefix+"metrics", metrics)


def main():
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (OUT / "weights").mkdir(exist_ok=True)
    df, x, y, blocks = dataset()
    train, v = blocks["train"], blocks["valid"]
    split = df[["Num", "cycle", "grip_lost", "Timestamp"]].copy()
    for part, ids in blocks.items():
        assert len(set(y[ids])) == 2
        split.loc[ids, "part"] = part
        print(
            part,
            len(ids),
            df.cycle.iloc[ids].nunique(),
            sum(y[ids]),
            df.cycle.iloc[ids[y[ids] == 1]].nunique(),
        )
    save("splits", split)
    save("audit", x.agg(["min", "max", "count"]).T.reset_index())
    save("controls", list(controls()))
    coords = {}
    for extra in [False, True]:
        coords[extra], pipe = features(x, train, extra)
        dump(
            "scale" + str(int(extra)),
            dict(
                median=pipe[0].statistics_.tolist(),
                mean=pipe[-1].mean_.tolist(),
                scale=pipe[-1].scale_.tolist(),
            ),
        )
    settings = {"base": {}, "tanh": dict(act="Tanh"), "sgd": dict(opt="SGD")}
    for k, values in dict(
        depth=[1, 3, 4],
        width=[8, 16, 64, 128, 256],
        lr=[0.00001, 0.0001, 0.01, 0.1],
        batch=[32, 512],
        wd=[0, 0.001, 0.01, 0.1],
    ).items():
        for value in values:
            settings[k + str(value)] = {k: value}
    runs, history, cache = [], [], {}

    def run(name, seed=424, extra=False):
        key = f"{name}_{seed}_{int(extra)}"
        if key in cache:
            return cache[key]
        state, info, log, p = fit(coords[extra], y, train, v, seed=seed, **settings[name])
        torch.save(state, OUT / "weights" / (key + ".pt"))
        runs.append(dict(key=key, name=name, extra=extra, **info))
        history.extend(dict(key=key, **row) for row in log)
        cache[key] = p
        return p

    for name in settings:
        run(name)
    leaders = [r["name"] for r in sorted(runs, key=lambda r: -r["ap"])[:2]]
    seeds = range(424, 429)
    for name in leaders:
        for seed in seeds:
            run(name, seed)

    def score(name):
        return np.mean([r["ap"] for r in runs if r["name"] == name and not r["extra"]])

    winner = max(leaders, key=score)
    pred = {}
    for name in leaders:
        for extra in [False, True] if name == winner else [False]:
            key = ("rms" if extra else "mlp") if name == winner else "runner"
            samples = [run(name, seed, extra) for seed in seeds]
            pred.update({key + str(j): a for j, a in enumerate(samples)})
            pred[key] = np.mean(samples, axis=0, dtype=np.float64)
    save("runs", runs)
    save("history", history)
    seconds = {}
    for name, m in [
        ("logit", LogisticRegression(class_weight="balanced", max_iter=1000)),
        (
            "boost",
            HistGradientBoostingClassifier(
                max_iter=100,
                max_leaf_nodes=15,
                early_stopping=False,
                class_weight="balanced",
                random_state=424,
            ),
        ),
    ]:
        t = perf_counter()
        m.fit(coords[False][train], y[train])
        seconds[name] = perf_counter() - t
        pred[name] = m.predict_proba(coords[False])[:, 1]
    # Store every float32 score losslessly against its float64 CSV threshold.
    pred = {key: a.astype(np.float64) for key, a in pred.items()}
    save("predictions", dict(row=df.Num, **pred))
    assess(y, blocks, df, pred)
    dump(
        "selection",
        dict(leaders=leaders, winner=winner, seconds=seconds, elapsed=perf_counter() - start),
    )
    print(len(runs), leaders, winner, seconds, perf_counter() - start)


if __name__ == "__main__":
    main()
