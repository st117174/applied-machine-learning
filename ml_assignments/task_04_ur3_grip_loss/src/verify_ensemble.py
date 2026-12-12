"""Audit the two UR3 training windows, frozen scores and paired comparisons.

No retraining is required. Only restore trusted weights from the study.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_array_equal
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import check
import core
from check import close, require
from ensemble import MODELS, OUT, WEIGHTS
from operating_point import CANDIDATES, PRIMARY, REFERENCE, REVIEW

STAGES = ("early", "updated")
BUDGETS = {"0.005", "0.01", "0.02", "0.05", "0.1", "half"}
KEY = ["stage", "model", "seed", "fold"]


def read(name, **options):
    return check.read(Path("ensemble") / name, **options)


def verify_manifest():
    for path in (Path("INTEGRATION.md"), OUT / "freeze.json"):
        expected = path.with_suffix(".sha256").read_text().split()[0]
        require(core.digest(path) == expected, str(path))
    lock = json.loads((OUT / "freeze.json").read_text())
    require(lock["configs"] == MODELS, "Frozen model specifications")
    require(lock["seeds"] == check.SEEDS, "Initial states")
    for path, digest in lock["files"].items():
        require(core.digest(path) == digest, path)
    expected = {str(f) for f in WEIGHTS.glob("*")}
    expected.update(
        [
            "INTEGRATION.md",
            str(OUT / "split.csv"),
            str(OUT / "folds.csv"),
            str(OUT / "validation.csv"),
        ]
    )
    require(expected <= lock["files"].keys(), "Weight manifest")
    return lock


def verify_split(meta):
    frame = read("split.csv")
    assert_array_equal(frame[["Num", "cycle", "y"]], meta[["Num", "cycle", "y"]])
    assert_array_equal(frame.early, meta.part.replace(dict.fromkeys("234", "D")))
    assert_array_equal(
        frame.updated.eq("L"), frame.cycle.isin(meta.cycle.unique()[-48:])
    )
    last = frame.updated.eq("L")
    require(frame.Num[last].min() > frame.Num[~last].max(), "Nonchronological L")
    require(frame.early[last].eq("T").all(), "L is not a subset of T")
    change = frame.early.eq("T") & ~last
    assert_array_equal(frame.early[~(change | last)], frame.updated[~(change | last)])
    groups = frame[change].groupby("cycle").y.max()
    require(len(groups) == 89, "Update window")
    train, cal = train_test_split(
        groups.index, test_size=19, stratify=groups, random_state=424
    )
    for ids, part in [(train, "D"), (cal, "C")]:
        require(
            frame.loc[frame.cycle.isin(ids), "updated"].eq(part).all(), "Updated split"
        )
    for stage in STAGES:
        require(frame.groupby("cycle")[stage].nunique().eq(1).all(), "Split cycle")
        require(frame.groupby(stage).y.nunique().eq(2).all(), "Missing class")
    return frame


def verify_folds(meta, frame, lock):
    roles, valid = read("folds.csv"), read("validation.csv")
    require(set(roles.stage) == set(valid.stage) == set(STAGES), "Training windows")
    for stage in STAGES:
        subset = frame[frame[stage].eq("D")]
        scores = valid[valid.stage.eq(stage)].sort_values("Num")
        assert_array_equal(scores[["Num", "cycle", "y"]], subset[["Num", "cycle", "y"]])
        groups = subset.groupby("cycle").y.max()
        if stage == "early":
            folds = [meta.cycle[meta.part.eq(k)].unique() for k in "234"]
        else:
            split = StratifiedKFold(3, shuffle=True, random_state=424)
            folds = [groups.index[test] for _, test in split.split(groups, groups)]
        stage_roles = roles[roles.stage.eq(stage)]
        require(set(stage_roles.fold) == set(scores.fold) == {1, 2, 3}, "Fold indices")
        for j, outer in enumerate(folds, 1):
            fold = stage_roles[stage_roles.fold.eq(j)].sort_values("Num")
            assert_array_equal(fold[["Num", "cycle"]], subset[["Num", "cycle"]])
            pool = groups.drop(outer)
            train, stop = train_test_split(
                pool.index, test_size=0.2, random_state=424 + j, stratify=pool
            )
            for role, ids in [("fit", train), ("stop", stop), ("score", outer)]:
                assert_array_equal(fold.role.eq(role), subset.cycle.isin(ids))
                require(
                    subset.y[subset.cycle.isin(ids)].nunique() == 2,
                    f"{stage}/{j}/{role}",
                )
            assert_array_equal(scores.fold.eq(j), subset.cycle.isin(outer))
        spec = lock[stage]
        weights = [0.5, 0.25, 0.75, 0.0, 1.0]
        assert_array_equal([r["weight"] for r in spec["candidates"]], weights)
        means, errors = [], []
        for candidate in spec["candidates"]:
            w = candidate["weight"]
            ap = np.array(
                [
                    average_precision_score(f.y, w * f.A + (1 - w) * f.B)
                    for _, f in scores.groupby("fold")
                ]
            )
            close(ap, candidate["blocks"], "Out-of-fold AP")
            means.append(ap.mean())
            errors.append(ap.std(ddof=1) / np.sqrt(ap.size))
            close([means[-1], errors[-1]], [candidate["mean"], candidate["se"]])
        best = int(np.argmax(means[:3]))
        alpha = weights[best] if means[best] - means[0] > errors[best] else 0.5
        require(alpha == spec["alpha"], "Blend selection")
        close(scores.Mix, alpha * scores.A + (1 - alpha) * scores.B)
    print(
        "Both windows, held-out cycles, nested stopping folds and blend selection verified."
    )


def verify_logs(lock):
    fits = read("fits.csv").set_index(KEY)
    expected = pd.MultiIndex.from_product(
        [STAGES, list(MODELS), check.SEEDS, range(4)], names=KEY
    )
    require(
        fits.index.is_unique
        and fits.index.sort_values().equals(expected.sort_values()),
        "Fit keys",
    )
    history = read("history.csv.gz")
    neural = {model for model, cfg in MODELS.items() if cfg["model"] == "MLP"}
    grouped = history.groupby(KEY)
    require(
        len(grouped) == len(STAGES) * len(neural) * len(check.SEEDS) * 4,
        "Training histories",
    )
    for key, block in grouped:
        stage, model, seed, fold = key
        require(model in neural, "Unexpected history")
        info = fits.loc[key]
        assert_array_equal(block.epoch, np.arange(1, info.epochs + 1))
        assert_array_equal(block.epoch[block.best.eq(1)], [info.chosen])
        if fold:
            best, chosen = np.inf, 0
            for epoch, loss in enumerate(block.val_loss, 1):
                if loss < best - 1e-5:
                    best, chosen = loss, epoch
                if epoch - chosen >= 12:
                    break
            require(
                chosen == info.chosen
                and epoch == info.epochs
                and (epoch - chosen == 12 or epoch == 100),
                "Invalid early stop",
            )
        else:
            steps = [fits.loc[(stage, model, seed, k), "chosen"] for k in (1, 2, 3)]
            require(info.epochs == info.chosen == np.median(steps), "Refit epochs")
            require(block.val_loss.isna().all(), "Refit used validation data")
    for stage, model in product(STAGES, MODELS):
        spec = lock[stage]["models"][model]
        steps = [fits.loc[(stage, model, seed, 0), "epochs"] for seed in check.SEEDS]
        assert_array_equal(steps, spec["epochs"])
    print(
        f"Verified {len(fits)} fits and {len(history)} epochs, including the refit schedule."
    )


def verify_pipeline(pipe, x, name):
    if name not in ("B", "B0"):
        check.verify_pipe(pipe, x, MODELS[name])
        return
    impute, joint, scaler, damp = [item for _, item in pipe.steps]
    require(impute.strategy == "median", "Joint imputation")
    medians = np.nanmedian(x, axis=0)
    close(impute.statistics_, medians)
    data = np.where(np.isnan(x), medians, x)
    close(joint.scale_, np.maximum(np.median(np.abs(data[:, 12:18]), axis=0), 0.001))
    transformed = joint.transform(data)
    require(transformed.shape == (len(x), 52), "Joint signals")
    require(scaler.n_samples_seen_ == len(x), "Joint training rows")
    close(scaler.mean_, transformed.mean(axis=0))
    close(scaler.var_, transformed.var(axis=0))
    scales = np.ones(52)
    if name == "B":
        scales[np.r_[6:12, 33:39]] = 0.05
    close(damp.transform(np.ones((1, 52)))[0], scales, "Temperature adjustment")


def verify_limits(y, scores, limits):
    require(set(scores) == set(limits), "Calibration models")
    for name, rules in limits.items():
        require(set(rules) == BUDGETS, "Threshold grid")
        for budget, threshold in rules.items():
            check.check_cutoff(scores[name][y == 0], budget, threshold)


def verify_predictions(x, y, frame, lock):
    p = read("predictions.csv")
    require(set(p.stage) == set(STAGES), "Missing scores")
    updated_cal = frame.updated.eq("C").to_numpy()
    predictions = {}
    for stage in STAGES:
        spec = lock[stage]
        train = frame[stage].eq("D").to_numpy()
        keep = ~train if stage == "early" else frame.updated.isin(["C", "L"]).to_numpy()
        saved = p[p.stage.eq(stage)].copy()
        assert_array_equal(
            saved[["Num", "cycle", "y", "part"]],
            frame.loc[keep, ["Num", "cycle", "y", stage]],
        )
        saved.index = frame.index[keep]
        predictions[stage] = saved
        recal = {}
        for name, cfg in MODELS.items():
            values, expanded = [], []
            for seed in check.SEEDS:
                tag = f"{stage}_{name}_{seed}"
                model, pipe = core.restore(
                    tag, cfg, spec["models"][name]["dim"], seed, WEIGHTS
                )
                verify_pipeline(pipe, x[train], name)
                member = np.empty(len(saved))
                for part in saved.part.unique():
                    local = saved.part.eq(part).to_numpy()
                    points = x[saved.index[local]]
                    member[local] = core.score(model, pipe.transform(points))
                close(member, saved[f"{name}_{seed}"], tag)
                values.append(member)
                if stage == "early" and name in ("A", "B"):
                    expanded.append(core.score(model, pipe.transform(x[updated_cal])))
            close(saved[name], np.mean(values, axis=0), name)
            if expanded:
                recal[name] = np.mean(expanded, axis=0)
        alpha = spec["alpha"]
        close(saved.Mix, alpha * saved.A + (1 - alpha) * saved.B)
        cal = saved[saved.part.eq("C")]
        verify_limits(
            cal.y.to_numpy(),
            {name: cal[name].to_numpy() for name in (*MODELS, "Mix")},
            spec["thresholds"],
        )
        if recal:
            recal["Mix"] = alpha * recal["A"] + (1 - alpha) * recal["B"]
            verify_limits(y[updated_cal], recal, lock["recalibrated"])
    print(
        "Verified 60 restored estimators, training statistics and all calibration thresholds."
    )
    return predictions


def verify_calibration(meta, lock, predictions):
    """Check every frozen cutoff and every withheld-cycle decision independently."""
    table = read("calibration.csv").set_index(["stage", "method", "budget"])
    limits = read("cycle_cutoffs.csv").set_index(["stage", "cycle", "budget"])
    require(
        table.index.is_unique and limits.index.is_unique, "Duplicate calibration rows"
    )
    require(
        PRIMARY == "0.005" and REFERENCE == "0.02" and REVIEW == "0.05",
        "Operating policy",
    )
    total = 0
    for stage, scored in predictions.items():
        data = scored.loc[scored.part.eq("C")].copy()
        data["series"] = meta.loc[data.index, "series"]
        assert_array_equal(data.y, meta.loc[data.index, "y"])
        positive = data.y.eq(1)
        marked = set(data.loc[positive, "cycle"])
        negative = set(data.cycle) - marked
        coverage = {}
        withheld = {}
        for budget in BUDGETS:
            cutoff = lock[stage]["thresholds"]["Mix"][budget]
            require(
                table.loc[(stage, "calibration", budget), "threshold"] == cutoff,
                "Calibration threshold",
            )
            excluded = pd.Series(False, index=data.index)
            for cycle in data.cycle.unique():
                keep = data.cycle.eq(cycle)
                bound = limits.loc[(stage, cycle, budget), "threshold"]
                check.check_cutoff(
                    data.loc[~keep & ~positive, "Mix"].to_numpy(), budget, bound
                )
                excluded.loc[keep] = data.loc[keep, "Mix"].ge(bound)
                total += 1
            for method, on in [
                ("calibration", data.Mix.ge(cutoff)),
                ("held_cycle", excluded),
            ]:
                row = table.loc[stage, method, budget]
                hits = data[positive & on]
                expected = dict(
                    tp=len(hits),
                    fp=(~positive & on).sum(),
                    tn=(~positive & ~on).sum(),
                    fn=(positive & ~on).sum(),
                    cycles_hit=hits.cycle.nunique(),
                    runs_hit=hits.series.nunique(),
                    cycles_false=len(set(data.loc[on, "cycle"]) & negative),
                    positive_cycles=len(marked),
                    negative_cycles=len(negative),
                    runs=data.loc[positive, "series"].nunique(),
                )
                require(
                    all(row[k] == v for k, v in expected.items()),
                    f"Alarm counts {stage} {method} {budget}",
                )
                groups = coverage if method == "calibration" else withheld
                groups[budget] = (set(hits.cycle), set(hits.series))
        require(
            withheld[PRIMARY] == withheld[REFERENCE] == coverage[REFERENCE],
            f"Cycle and run coverage with each cycle withheld: {stage}",
        )
        eligible = [
            (table.loc[(stage, "calibration", b), "fp"], float(b))
            for b in CANDIDATES
            if coverage[b] == coverage[REFERENCE]
        ]
        require(min(eligible)[1] == float(PRIMARY), f"Calibration choice {stage}")
    require(
        len(limits) == total and len(table) == 2 * len(BUDGETS) * len(STAGES),
        "Calibration row count",
    )
    print(
        f"Verified both calibration samples, {total} held-cycle cutoffs and primary policy."
    )


def verify_alarm_timing(meta, lock, predictions):
    """Match the first correct alarms by run and the positive records by row ID."""
    scored = predictions["updated"]
    limits = lock["updated"]["thresholds"]["Mix"]
    first = {}
    records = {}
    for budget in (REFERENCE, PRIMARY):
        selected = scored.y.eq(1) & scored.Mix.ge(limits[budget])
        hits = meta.loc[scored.index[selected & scored.part.eq("C")]]
        first[budget] = hits.groupby(["cycle", "series"]).utc.min()
        records[budget] = set(scored.loc[selected & scored.part.eq("L"), "Num"])
    require(
        first[PRIMARY].index.equals(first[REFERENCE].index), "Matched positive runs"
    )
    delay = (first[PRIMARY] - first[REFERENCE]).dt.total_seconds()
    changed = delay[delay.ne(0)]
    require(len(changed) == 1 and changed.index[0][0] == 64, "First alarm by cycle")
    close(changed.to_numpy(), np.array([1.004]), "First correct alarm delay")
    require(records[PRIMARY] == records[REFERENCE], "Matched detections on L")
    print(
        "Verified first alarm times on the extended calibration set and matched detections on L."
    )


def verify_tests(meta, frame, lock, predictions):
    metrics = read("metrics.csv").set_index(["part", "stage", "model", "budget"])
    pairs = read("paired.csv").set_index(
        ["part", "stage", "reference_stage", "reference"]
    )
    require(pairs.budget.eq(float(PRIMARY)).all(), "Budget for paired intervals")
    require(metrics.index.is_unique and pairs.index.is_unique, "Duplicate metric keys")
    rows_seen = pairs_seen = 0
    for i, part in enumerate("ITL"):
        subset = meta[frame["updated" if part == "L" else "early"].eq(part)]
        classes = subset.groupby("cycle").y.max().to_numpy()
        draws = np.zeros((2000, len(classes)))
        rng = np.random.default_rng(2026 + i)
        for group in (0, 1):
            n = int((classes == group).sum())
            draws[:, classes == group] = rng.multinomial(n, [1 / n] * n, size=2000)
        stages = (*STAGES, "recalibrated") if part == "L" else ("early",)
        distributions = {}
        for stage in stages:
            recal = stage == "recalibrated"
            rules = lock["recalibrated"] if recal else lock[stage]["thresholds"]
            base = predictions["early" if recal else stage]
            for model, limits in rules.items():
                scores = base.loc[subset.index, model].to_numpy()
                for budget, threshold in limits.items():
                    saved = metrics.loc[part, stage, model, budget]
                    check.verify_outcome(subset, scores, threshold, saved)
                    rows_seen += 1
                    require(
                        saved.primary == (budget == PRIMARY), "Primary operating point"
                    )
                    if budget == PRIMARY:
                        sim = check.bootstrap(subset, scores, threshold, draws)
                        check.verify_intervals(sim, saved)
                        distributions[stage, model] = sim
        for stage in stages:
            for (reference, model), dist in distributions.items():
                # Compare models within the same window and blends across windows.
                if model == "Mix" and stage == reference:
                    continue
                if model != "Mix" and stage != reference:
                    continue
                delta = distributions[stage, "Mix"] - dist
                check.verify_intervals(delta, pairs.loc[part, stage, reference, model])
                pairs_seen += 1
    require(
        len(metrics) == rows_seen and len(pairs) == pairs_seen, "Unexpected metric rows"
    )
    print(f"Verified {rows_seen} test rows and {pairs_seen} paired cycle intervals.")


def main():
    lock = verify_manifest()
    x, y, meta = core.dataset()
    frame = verify_split(meta)
    current = x[frame.early.eq("D"), 18]
    require(np.isfinite(current).sum() == lock["tool_count"], "Tool current count")
    require(
        np.sum((current >= 0.1) & (current <= 0.15)) == lock["gap_count"],
        "Tool current interval",
    )
    verify_folds(meta, frame, lock)
    verify_logs(lock)
    predictions = verify_predictions(x, y, frame, lock)
    verify_calibration(meta, lock, predictions)
    verify_alarm_timing(meta, lock, predictions)
    verify_tests(meta, frame, lock, predictions)


if __name__ == "__main__":
    main()
