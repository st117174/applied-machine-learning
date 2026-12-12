"""Two complementary networks, nested group validation and delayed recalibration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import core
from assess import bootstrap, indicators, intervals
from core import R, S, dataset, digest, fit, score
from freeze import cutpoints
from operating_point import PRIMARY, audit

OUT = R / "ensemble"
WEIGHTS = OUT / "weights"
ALPHAS = [0.50, 0.25, 0.75]
MODELS = {
    "A": dict(core.BASE, features="damped", batch=16),
    "B": dict(core.BASE, features="joint", width=64, batch=128, dropout=0.2, l2=0.001),
    "B0": dict(
        core.BASE, features="joint_full", width=64, batch=128, dropout=0.2, l2=0.001
    ),
    "Raw": dict(core.BASE, batch=16),
    "LR": dict(model="LR", features="raw", C=0.1, balance=0.0),
    "HGB": dict(model="HGB", features="aug", balance=0.0, steps=100, leaves=5, l2=0.1),
}


class JointSignals(TransformerMixin, BaseEstimator):
    """Within-row descriptors. Motion scales are learned on the fitting cycles only."""

    def fit(self, x, y=None):
        self.scale_ = np.maximum(np.median(np.abs(x[:, 12:18]), axis=0), 0.001)
        return self

    def transform(self, x):
        i, t, v = x[:, :6], x[:, 6:12], x[:, 12:18]
        irms = np.sqrt(np.mean(i**2, axis=1))
        vrms = np.sqrt(np.mean(v**2, axis=1))
        return np.column_stack(
            [
                x,
                irms,
                vrms,
                np.abs(v),
                np.abs(i),
                t - t.mean(axis=1, keepdims=True),
                np.arcsinh(v / self.scale_),
                i * v,
                x[:, 18] * vrms,
            ]
        )


class TemperatureScale(TransformerMixin, BaseEstimator):
    def __init__(self, scale):
        self.scale = scale

    def fit(self, x, y=None):
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, x):
        z = x.copy()
        z[:, 6:12] *= self.scale
        z[:, 33:39] *= self.scale
        return z


def transformer(key):
    if key in ("B", "B0"):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            JointSignals(),
            StandardScaler(),
            TemperatureScale(0.05 if key == "B" else 1.0),
        )
    return core.pipeline(MODELS[key])


def partitions(m):
    """Preserve the early split, add labelled cycles only in the second experiment."""
    ids = m.cycle.unique()
    late = m.cycle.isin(ids[192:])
    assert m.loc[late, "Num"].min() > m.loc[~late, "Num"].max()
    early = m.part.replace({"2": "D", "3": "D", "4": "D"})
    middle = m.loc[~late & early.eq("T")].groupby("cycle").y.max()
    assert len(middle) == 89
    add, cal = train_test_split(
        middle.index, test_size=19, stratify=middle, random_state=424
    )
    updated = early.copy()
    updated.loc[m.cycle.isin(add)] = "D"
    updated.loc[m.cycle.isin(cal)] = "C"
    updated.loc[late] = "L"
    frame = m[["Num", "cycle", "y"]].assign(early=early, updated=updated)
    for stage in ["early", "updated"]:
        assert frame.groupby("cycle")[stage].nunique().eq(1).all()
        assert frame.groupby(stage).y.nunique().eq(2).all()
    return frame


def folds(m, train, stage):
    labels = m[train].groupby("cycle").y.max()
    if stage == "early":
        outer = [m.part.eq(str(k)).to_numpy() for k in (2, 3, 4)]
    else:
        split = StratifiedKFold(3, shuffle=True, random_state=424)
        outer = [
            m.cycle.isin(labels.index[v]).to_numpy()
            for _, v in split.split(labels, labels)
        ]
    for j, valid in enumerate(outer, 1):
        pool = labels.loc[~labels.index.isin(m.loc[valid, "cycle"])]
        fit_ids, stop_ids = train_test_split(
            pool.index, test_size=0.2, random_state=424 + j, stratify=pool
        )
        fit_rows = m.cycle.isin(fit_ids).to_numpy()
        stop = m.cycle.isin(stop_ids).to_numpy()
        for block in (fit_rows, stop, valid):
            assert m.loc[block, "y"].nunique() == 2
        assert np.array_equal(fit_rows.astype(int) + stop + valid, train.astype(int))
        yield j, fit_rows, stop, valid


def blend(a, b, weight):
    return weight * a + (1 - weight) * b


def select(oof):
    rows = []
    for weight in ALPHAS + [0.0, 1.0]:
        ap = [
            average_precision_score(df.y, blend(df.A, df.B, weight))
            for _, df in oof.groupby("fold")
        ]
        rows.append(
            dict(
                weight=weight,
                mean=float(np.mean(ap)),
                se=float(np.std(ap, ddof=1) / np.sqrt(len(ap))),
                blocks=ap,
            )
        )
    best = max(rows[: len(ALPHAS)], key=lambda row: row["mean"])
    weight = 0.5 if rows[0]["mean"] >= best["mean"] - best["se"] else best["weight"]
    return weight, rows


def train():
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    assert digest("INTEGRATION.md") == Path("INTEGRATION.sha256").read_text().split()[0]
    x, y, m = dataset()
    parts = partitions(m)
    parts.to_csv(OUT / "split.csv", index=False)
    initial = x[parts.early.eq("D"), 18]
    spec = dict(
        configs=MODELS,
        seeds=S,
        tool_count=int(np.isfinite(initial).sum()),
        gap_count=int(((initial >= 0.10) & (initial <= 0.15)).sum()),
    )
    fits, history, oofs, roles = [], [], [], []
    for stage in ("early", "updated"):
        tr = parts[stage].eq("D").to_numpy()
        cal = parts[stage].eq("C").to_numpy()
        blocks = []
        for j, learning, stopping, valid in folds(m, tr, stage):
            role = np.select(
                [learning, stopping, valid], ["fit", "stop", "score"], default="unused"
            )
            roles.append(
                parts.loc[tr, ["Num", "cycle"]].assign(
                    stage=stage, fold=j, role=role[tr]
                )
            )
            out = parts.loc[valid, ["Num", "cycle", "y"]].assign(stage=stage, fold=j)
            for name, cfg in MODELS.items():
                pipe = transformer(name)
                a = pipe.fit_transform(x[learning])
                z = pipe.transform(x[valid])
                val = (pipe.transform(x[stopping]), y[stopping])
                ps = []
                for seed in S:
                    net, info, hist = fit(cfg, a, y[learning], seed, val)
                    key = dict(stage=stage, fold=j, model=name, seed=seed)
                    fits.append({**key, **info})
                    history.extend([{**key, **h} for h in hist])
                    ps.append(score(net, z))
                out[name] = np.mean(ps, axis=0)
            blocks.append(out)
        oof = pd.concat(blocks)
        alpha, candidates = select(oof)
        oof["Mix"] = blend(oof.A, oof.B, alpha)
        oofs.append(oof)
        forecasts, locked = {}, {}
        # Refit on every development cycle. Only calibration scores are computed here.
        for name, cfg in MODELS.items():
            pipe = transformer(name)
            a = pipe.fit_transform(x[tr])
            z = pipe.transform(x[cal])
            ps, steps = [], []
            for seed in S:
                epochs = int(
                    np.median(
                        [
                            r["chosen"]
                            for r in fits
                            if r["stage"] == stage
                            and r["model"] == name
                            and r["seed"] == seed
                            and r["fold"]
                        ]
                    )
                )
                net, info, hist = fit(cfg, a, y[tr], seed, epochs=epochs)
                key = dict(stage=stage, fold=0, model=name, seed=seed)
                fits.append({**key, **info})
                history.extend([{**key, **h} for h in hist])
                core.retain(f"{stage}_{name}_{seed}", net, pipe, WEIGHTS)
                ps.append(score(net, z))
                steps.append(info["chosen"])
            forecasts[name] = np.mean(ps, axis=0)
            locked[name] = dict(epochs=steps, dim=a.shape[1])
        forecasts["Mix"] = blend(forecasts["A"], forecasts["B"], alpha)
        thresholds = {k: cutpoints(v, y[cal]) for k, v in forecasts.items()}
        if stage == "early":
            both = parts.updated.eq("C").to_numpy()
            components = {}
            for k in ("A", "B"):
                members = []
                for seed in S:
                    net, pipe = core.restore(
                        f"{stage}_{k}_{seed}",
                        MODELS[k],
                        locked[k]["dim"],
                        seed,
                        WEIGHTS,
                    )
                    members.append(score(net, pipe.transform(x[both])))
                components[k] = np.mean(members, axis=0)
            components["Mix"] = blend(components["A"], components["B"], alpha)
            spec["recalibrated"] = {
                k: cutpoints(v, y[both]) for k, v in components.items()
            }
        spec[stage] = dict(
            models=locked, alpha=alpha, candidates=candidates, thresholds=thresholds
        )
        print(
            stage,
            "A weight",
            alpha,
            "mean APs",
            [round(i["mean"], 4) for i in candidates],
            flush=True,
        )
    pd.DataFrame(fits).to_csv(OUT / "fits.csv", index=False)
    pd.DataFrame(history).to_csv(
        OUT / "history.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.concat(oofs).to_csv(OUT / "validation.csv", index=False)
    pd.concat(roles).to_csv(OUT / "folds.csv", index=False)
    spec["files"] = {
        str(p): digest(p)
        for p in [
            Path("INTEGRATION.md"),
            OUT / "split.csv",
            OUT / "folds.csv",
            OUT / "validation.csv",
            *sorted(WEIGHTS.glob("*")),
        ]
    }
    core.save("ensemble/freeze.json", spec)
    (OUT / "freeze.sha256").write_text(
        digest(OUT / "freeze.json") + "  results/ensemble/freeze.json\n"
    )


def predictions(x, parts, spec, stage):
    mask = parts[stage].isin({"early": ["C", "T", "I"], "updated": ["C", "L"]}[stage])
    pred = parts.loc[mask, ["Num", "cycle", "y"]].assign(
        stage=stage, part=parts.loc[mask, stage]
    )
    # Keep batches identical to those used to set the thresholds.
    for name, cfg in spec["configs"].items():
        for seed in spec["seeds"]:
            net, pipe = core.restore(
                f"{stage}_{name}_{seed}",
                cfg,
                spec[stage]["models"][name]["dim"],
                seed,
                WEIGHTS,
            )
            for label in pred.part.unique():
                keep = pred.part.eq(label)
                pred.loc[keep, f"{name}_{seed}"] = score(
                    net, pipe.transform(x[pred.index[keep]])
                )
        pred[name] = pred[[f"{name}_{s}" for s in spec["seeds"]]].mean(axis=1)
    pred["Mix"] = blend(pred.A, pred.B, spec[stage]["alpha"])
    return pred


def assess():
    assert digest(OUT / "freeze.json") == (OUT / "freeze.sha256").read_text().split()[0]
    spec = json.loads((OUT / "freeze.json").read_text())
    assert all(digest(p) == h for p, h in spec["files"].items())
    x, _, m = dataset()
    parts = partitions(m)
    pred = {stage: predictions(x, parts, spec, stage) for stage in ["early", "updated"]}
    calibration = {}
    for stage, frame in pred.items():
        c = frame.loc[frame.part.eq("C"), ["Num", "cycle", "y", "part", "Mix"]].copy()
        c["series"] = m.loc[c.index, "series"]
        calibration[stage] = c
    audit(calibration, {s: spec[s]["thresholds"]["Mix"] for s in calibration}, OUT)
    pd.concat(pred.values()).to_csv(OUT / "predictions.csv", index=False)
    rows, differences = [], []
    for i, part in enumerate(["I", "T", "L"]):
        mask = parts["updated" if part == "L" else "early"].eq(part)
        b = m[mask]
        labels = b.groupby("cycle").y.max().to_numpy()
        rng = np.random.default_rng(2026 + i)
        draws = np.zeros((2000, len(labels)), int)
        for group in [labels == 0, labels == 1]:
            n = group.sum()
            draws[:, group] = rng.multinomial(n, np.full(n, 1 / n), size=2000)
        matrices = {}
        for stage in ["early", "recalibrated", "updated"] if part == "L" else ["early"]:
            current = "early" if stage == "recalibrated" else stage
            thresholds = (
                spec["recalibrated"]
                if stage == "recalibrated"
                else spec[stage]["thresholds"]
            )
            for name, cuts in thresholds.items():
                p = pred[current].loc[b.index, name].to_numpy()
                for budget, threshold in cuts.items():
                    key = dict(
                        part=part,
                        stage=stage,
                        model=name,
                        budget=budget,
                        primary=budget == PRIMARY,
                    )
                    row = indicators(b, p, threshold)
                    if budget == PRIMARY:
                        matrix = bootstrap(b, p, threshold, draws)
                        matrices[(stage, name)] = matrix
                        row.update(intervals(matrix))
                    rows.append({**key, **row})
        for stage, name in matrices:
            if name == "Mix":
                for other in matrices:
                    if other != (stage, name) and (
                        other[0] == stage or other[1] == "Mix"
                    ):
                        delta = matrices[stage, name] - matrices[other]
                        differences.append(
                            dict(
                                part=part,
                                stage=stage,
                                reference_stage=other[0],
                                reference=other[1],
                                budget=PRIMARY,
                                **intervals(delta),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(differences).to_csv(OUT / "paired.csv", index=False)
    print(
        pd.DataFrame(rows)
        .query("primary")[
            ["part", "stage", "model", "tp", "fp", "ap", "cycles_hit", "runs_hit"]
        ]
        .to_string(index=False)
    )
