"""Train and tune classifiers using grouped training folds and separate validation."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import (
    CFG,
    FIELDS,
    NINE,
    OUT,
    SEED,
    cv_recall,
    load_data,
    operating_point,
    score,
    save_json,
)


def estimators():
    def standardised(model):
        return Pipeline([("scale", StandardScaler()), ("clf", model)])

    return {
        "Dummy": DummyClassifier(strategy="prior"),
        "LR": standardised(LogisticRegression(max_iter=1000)),
        "kNN": standardised(KNeighborsClassifier()),
        "SVM": standardised(SVC(cache_size=256)),
        "Tree": DecisionTreeClassifier(random_state=SEED),
        "RF": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "HGB": HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
    }


def grid_fit(family, features, X, y, folds, name):
    search = GridSearchCV(
        estimators()[family],
        CFG["grids"][family],
        scoring={"recall5": cv_recall, "bal": "balanced_accuracy"},
        refit="recall5",
        cv=folds,
        return_train_score=True,
        n_jobs=CFG["parallel_jobs"],
        error_score="raise",
    )
    search.fit(X[features], y)
    rows = []
    for i, params in enumerate(search.cv_results_["params"]):
        for j in range(len(folds)):
            row = {
                "method": name,
                "candidate": i,
                "params": json.dumps(params, sort_keys=True),
                "fold": j,
                "selected": i == search.best_index_,
            }
            for key in ["test_recall5", "train_bal", "test_bal"]:
                row[key] = search.cv_results_[f"split{j}_{key}"][i]
            rows.append(row)
    print(f"{name}: CV recall at 5% = {search.best_score_:.4f}, {search.best_params_}", flush=True)
    return search.best_estimator_, search.best_params_, float(search.best_score_), rows


def sensitivity(X, y, folds, models):
    scaling, stages, seeds = [], [], []
    for i, (train, valid) in enumerate(folds):
        xt, xv = X.iloc[train], X.iloc[valid]
        for family in ["Tree", "RF"]:
            for scaled in [False, True]:
                raw = clone(models[family])
                model = make_pipeline(StandardScaler(), raw) if scaled else raw
                model.fit(xt, y[train])
                scaling.append(
                    {
                        "family": family,
                        "fold": i,
                        "scaled": scaled,
                        "recall5": cv_recall(model, xv, y[valid]),
                        "balanced_error": 1 - balanced_accuracy_score(y[valid], model.predict(xv)),
                    }
                )
        for rate in CFG["grids"]["HGB"]["learning_rate"]:
            model = clone(models["HGB"]).set_params(learning_rate=rate, max_iter=180)
            model.fit(xt, y[train])
            for iteration, proba in enumerate(model.staged_predict_proba(xv), 1):
                stages.append(
                    {
                        "fold": i,
                        "rate": rate,
                        "iteration": iteration,
                        "balanced_error": 1
                        - balanced_accuracy_score(y[valid], proba.argmax(axis=1)),
                    }
                )
        if i == 0:
            for seed in CFG["forest_seeds"]:
                tree = DecisionTreeClassifier(random_state=seed).fit(xt, y[train])
                error = 1 - balanced_accuracy_score(y[valid], tree.predict(xv))
                seeds.append({"model": "Tree", "seed": seed, "trees": 1, "balanced_error": error})
                forest = clone(models["RF"]).set_params(random_state=seed, warm_start=True)
                for n in CFG["forest_sizes"]:
                    forest.set_params(n_estimators=n).fit(xt, y[train])
                    error = 1 - balanced_accuracy_score(y[valid], forest.predict(xv))
                    seeds.append({"model": "RF", "seed": seed, "trees": n, "balanced_error": error})
    for name, rows in [("scaling", scaling), ("stages", stages), ("seeds", seeds)]:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def train():
    X, y, _ = load_data()
    partition = pd.read_csv(OUT / "splits.csv")
    mask = partition.partition.eq("train").to_numpy()
    valid = partition.partition.eq("validation").to_numpy()
    xt, yt = X.loc[mask], y[mask]
    cv_id = partition.loc[mask, "fold"].to_numpy()
    folds = [(np.flatnonzero(cv_id != j), np.flatnonzero(cv_id == j)) for j in range(CFG["folds"])]
    models, settings, means, rows = {}, {}, {}, []
    for family in CFG["grids"]:
        model, params, mean, records = grid_fit(family, FIELDS, xt, yt, folds, family)
        models[family], settings[family], means[family] = model, params, mean
        rows.extend(records)
    winner = max(means, key=means.get)
    reduced, params, mean, records = grid_fit(winner, NINE, xt, yt, folds, "Nine")
    models["Nine"], settings["Nine"], means["Nine"] = reduced, params, mean
    rows.extend(records)
    pd.DataFrame(rows).to_csv(OUT / "search.csv", index=False)
    sensitivity(xt, yt, folds, models)
    importance = permutation_importance(
        models[winner],
        X.loc[valid],
        y[valid],
        scoring=cv_recall,
        n_repeats=CFG["permutation_repeats"],
        random_state=SEED,
    )
    pd.DataFrame(importance.importances.T, columns=FIELDS).rename_axis("repeat").to_csv(
        OUT / "importance.csv"
    )
    thresholds, val_scores = [], {}
    for name in [*models, "Angle"]:
        fields = NINE if name == "Nine" else FIELDS
        scores = (
            -X.loc[valid, "fAlpha"].to_numpy()
            if name == "Angle"
            else score(models[name], X.loc[valid, fields])
        )
        threshold, recall, fpr = operating_point(y[valid], scores)
        val_scores[name] = scores
        thresholds.append(
            {"method": name, "threshold": threshold, "val_recall": recall, "val_fpr": fpr}
        )
    pd.DataFrame(thresholds).to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(val_scores).assign(row=np.flatnonzero(valid) + 1, gamma=y[valid]).to_csv(
        OUT / "validation_scores.csv", index=False
    )
    save_json("selection.json", {"winner": winner, "settings": settings, "mean_cv": means})
    joblib.dump(models, OUT / "models.joblib", compress=3)
    print("Model selection and validation thresholds fixed.", flush=True)


if __name__ == "__main__":
    train()
