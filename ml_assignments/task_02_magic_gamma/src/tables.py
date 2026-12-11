"""Format the numerical report material from the recorded experiment."""

import json

import pandas as pd
from sklearn.metrics import roc_auc_score

from common import CFG, OUT, ROOT

GEN = ROOT / "reports" / "generated"


def read(name):
    return pd.read_csv(OUT / (name + ".csv"), float_precision="round_trip")


def render(lang):
    ru = lang == "ru"

    def f(v, n=3):
        value = f"{v:.{n}f}"
        return value.replace(".", "{,}") if ru else value

    def rows(name, data):
        value = "\n".join(" & ".join(str(x) for x in row) + r" \\" for row in data)
        (GEN / f"{name}_{lang}.tex").write_text(value + "\n")

    selection = json.loads((OUT / "selection.json").read_text())
    w = selection["winner"]
    audit = json.loads((OUT / "audit.json").read_text())
    fit = read("search")
    sd = fit[fit.selected].groupby("method").test_recall5.std()
    metrics = read("metrics").set_index("method")
    val = read("thresholds").set_index("method")
    regimes = read("regimes")
    pred = read("predictions")
    methods = list(CFG["grids"])
    names = {**{k: k for k in methods}, "Nine": "HGB (9)", "Angle": "Угол" if ru else "Angle"}
    counts = audit["class_counts"]
    partitions = {
        "train": ("Обучение", "Training"),
        "validation": ("Выбор порога", "Threshold selection"),
        "test": ("Тест", "Test"),
    }
    rows(
        "split",
        [
            [partitions[k][not ru], d["h"], d["g"], d["h"] + d["g"]]
            for k in partitions
            for d in [counts[k]]
        ],
    )
    cv_rows = []
    for name in methods + ["Nine"]:
        params = selection["settings"][name]
        order = {
            "Dummy": [],
            "LR": ["clf__C"],
            "kNN": ["clf__n_neighbors", "clf__weights"],
            "SVM": ["clf__C", "clf__gamma"],
            "Tree": ["max_depth", "min_samples_leaf"],
            "RF": ["n_estimators", "max_features", "min_samples_leaf"],
            "HGB": ["max_iter", "learning_rate", "max_leaf_nodes"],
        }[w if name == "Nine" else name]
        vals = []
        for key in order:
            value = params[key]
            if value is None:
                vals.append(r"$\infty$")
            elif value == "sqrt":
                vals.append(r"$\sqrt{p}$")
            elif value == "distance":
                vals.append(r"$1/d$")
            elif isinstance(value, float):
                vals.append(f(value, 2))
            else:
                vals.append(str(value))
        cv_rows.append(
            [
                names[name],
                ", ".join(vals) or "—",
                f(selection["mean_cv"][name]),
                f(sd[name]),
                f(metrics.loc[name, "recall"]),
            ]
        )
    rows("models", cv_rows)
    rows(
        "metrics",
        [
            [
                names[k],
                *[
                    f(metrics.loc[k, c])
                    for c in [
                        "accuracy",
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "roc_auc",
                        "pr_auc",
                    ]
                ],
            ]
            for k in metrics.index
        ],
    )
    rows(
        "confusion",
        [
            [names[k], *[int(metrics.loc[k, c]) for c in ["tn", "fp", "fn", "tp"]]]
            for k in metrics.index
        ],
    )
    rows(
        "operating",
        [
            [
                names[k],
                f((-1 if k == "Angle" else 1) * val.loc[k, "threshold"], 4),
                f(100 * val.loc[k, "val_recall"], 2),
                f(100 * val.loc[k, "val_fpr"], 2),
                f(100 * metrics.loc[k, "recall"], 2),
                f(100 * metrics.loc[k, "fpr"], 2),
            ]
            for k in ["Angle", "Nine", w]
        ],
    )
    c = read("contrasts")
    intervals = []
    for a, b in [(w, "Angle"), (w, "Nine"), ("Nine", "Angle")]:
        rr = [names[a] + " – " + names[b]]
        for metric in ["recall", "fpr"]:
            z = c[(c.a == a) & (c.b == b) & (c.metric == metric)].iloc[0]
            rr.extend(
                [
                    f(100 * z.difference, 2),
                    "[" + f(100 * z.low, 2) + "; " + f(100 * z.high, 2) + "]",
                ]
            )
        intervals.append(rr)
    rows("contrasts", intervals)
    scale = read("scaling").groupby(["family", "scaled"])[["recall5", "balanced_error"]].mean()
    rows(
        "scale",
        [
            [
                k,
                *[
                    f(scale.loc[(k, flag), col], 4)
                    for flag in [False, True]
                    for col in ["recall5", "balanced_error"]
                ],
            ]
            for k in ["Tree", "RF"]
        ],
    )
    rows(
        "regimes",
        [
            [
                s.feature,
                int(s.quartile),
                int(s.g),
                int(s.fn),
                f(100 * s.miss_rate, 1),
                int(s.h),
                int(s.fp),
                f(100 * s.fpr, 1),
            ]
            for s in regimes.itertuples()
        ],
    )
    importance = read("importance").drop(columns="repeat").mean()
    macros = {
        "Winner": w,
        "GainAngle": f(100 * (metrics.loc[w, "recall"] - metrics.loc["Angle", "recall"]), 2),
        "GainNine": f(100 * (metrics.loc[w, "recall"] - metrics.loc["Nine", "recall"]), 2),
        "FinalRecall": f(100 * metrics.loc[w, "recall"], 2),
        "FinalFpr": f(100 * metrics.loc[w, "fpr"], 2),
        "FinalFOne": f(metrics.loc[w, "f1"]),
        "NineRecall": f(100 * metrics.loc["Nine", "recall"], 2),
        "NineFpr": f(100 * metrics.loc["Nine", "fpr"], 2),
        "AngleRecall": f(100 * metrics.loc["Angle", "recall"], 2),
        "AngleFpr": f(100 * metrics.loc["Angle", "fpr"], 2),
        "AlphaCut": f(-val.loc["Angle", "threshold"], 4),
        "ImpAlpha": f(importance.fAlpha),
        "ImpWidth": f(importance.fWidth),
        "ImpLength": f(importance.fLength),
        "CvBest": f(selection["mean_cv"][w], 4),
        "CvForest": f(selection["mean_cv"]["RF"], 4),
        "MedianH": f(audit["angle_medians_train"][0], 2),
        "MedianG": f(audit["angle_medians_train"][1], 2),
    }
    for k, key in [(w, "Full"), ("Nine", "Without"), ("Angle", "Single")]:
        macros["Low" + key] = f(roc_auc_score(pred.gamma, pred[k], max_fpr=0.10))
    commands = [
        r"\newcommand{" + chr(92) + key + "}{" + value + "}" for key, value in macros.items()
    ]
    (GEN / f"values_{lang}.tex").write_text("\n".join(commands) + "\n")


if __name__ == "__main__":
    GEN.mkdir(parents=True, exist_ok=True)
    for lang in ["ru", "en"]:
        render(lang)
