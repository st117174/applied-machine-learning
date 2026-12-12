"""Recompute the audit and verify saved decisions and metrics, without fitting.

Run from the project root. As for all joblib files, only load trusted weights.
"""

import hashlib
import io
import json
import math
import os
import warnings
import zipfile
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import openpyxl
import pandas as pd
import torch
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold

from core import restore, score

ROOT = Path("results")
SEEDS = [11, 23, 37, 53, 71]
FAMILIES = ("LR", "LRX", "HGB", "MLP", "Raw", "NoT")
SIGNALS = (
    [f"Current_J{i}" for i in range(6)]
    + ["Temperature_T0"]
    + [f"Temperature_J{i}" for i in range(1, 6)]
    + [f"Speed_J{i}" for i in range(6)]
    + ["Tool_current"]
)
KEY = ["config", "fold", "seed"]


def read(name, **kwargs):
    # Pandas 3.1 uses round-trip precision by default.
    if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1):
        kwargs["float_precision"] = "round_trip"
    return pd.read_csv(ROOT / name, **kwargs)


def indexed(name, columns):
    frame = read(name).set_index(columns)
    require(frame.index.is_unique, f"Duplicate keys: {name}")
    return frame


def metadata(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, context=""):
    assert_allclose(x, y, rtol=2e-10, atol=1e-12, err_msg=context)


def verify_inputs():
    """Reconstruct cycle blocks, series starts and the time gap from original cells."""
    digest = hashlib.sha256(Path("PROTOCOL.md").read_bytes()).hexdigest()
    require(digest == Path("PROTOCOL.sha256").read_text().split()[0], "Protocol digest")
    raw = Path("data/ur3.zip").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == "233334eeb5370e594ea621796ca2d693bd4980cc2bb24fa749b1b633a4993c8d",
        "ZIP digest",
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        xlsx = archive.read("dataset_02052023.xlsx")
    require(
        hashlib.sha256(xlsx).hexdigest()
        == "f0f10917de9056908a82cec1aa459ddf9da2d2db70d269b128f99241c8796091",
        "XLSX digest",
    )
    book = openpyxl.load_workbook(io.BytesIO(xlsx), read_only=True, data_only=True)
    records = book.active.iter_rows(values_only=True, max_col=24)
    header = [c.strip() for c in next(records)]
    frame = pd.DataFrame(records, columns=header)
    book.close()
    split = read("split.csv")
    require(len(frame) == len(split) == 7409, "Sample size")
    assert_array_equal(frame.Num, np.arange(1, 7410))
    assert_array_equal(split.Num, frame.Num)
    assert_array_equal(split.cycle, frame.cycle)
    assert_array_equal(split.y, frame.grip_lost.astype(int))
    close(split.Temperature_T0, frame.Temperature_T0)
    x = frame[SIGNALS]
    assert_array_equal(split.missing, x.isna().sum(axis=1))
    date = pd.to_datetime(
        frame.Timestamp.str.replace('"', ""), utc=True, format="ISO8601"
    )
    assert_array_equal(pd.to_datetime(split.utc, utc=True, format="ISO8601"), date)
    step = date.diff().dt.total_seconds().to_numpy()
    require(np.all(step[1:] > 0), "Timestamps must be unique and ordered")
    cut = int(np.nanargmax(step))
    external = set(frame.cycle[cut:])
    assert_array_equal(split.part == "T", frame.cycle.isin(external))
    sequence = np.zeros(len(frame), dtype=int)
    serial = 0
    y, g = frame.grip_lost.to_numpy(), frame.cycle.to_numpy()
    for i in np.flatnonzero(y):
        if i == 0 or g[i] != g[i - 1] or step[i] > 2 or not y[i - 1]:
            serial += 1
        sequence[i] = serial
    assert_array_equal(split.series, sequence)
    inner = (step <= 2) & (g == np.roll(g, 1))
    audit = metadata("audit.json")
    full = x.notna().all(axis=1)
    chunks = frame.cycle[frame.cycle != frame.cycle.shift()]
    counts = frame.groupby("cycle").grip_lost.sum()
    require(audit["reused"] == chunks[chunks.duplicated()].tolist(), "Reused groups")
    require(audit["nans"] == x.isna().sum().to_dict(), "Missing cells")
    require(
        (audit["start"], audit["end"]) == (str(date.min()), str(date.max())),
        "Time span",
    )
    facts = dict(
        rows=len(frame),
        positive=y.sum(),
        groups=len(counts),
        marked=(counts > 0).sum(),
        quoted=frame.Timestamp.str.startswith('"').sum(),
        dt=np.nanmedian(step),
        dt_min=np.nanmin(step),
        gap=step[cut],
        gaps=sum(step > 2),
        gap_row=cut + 1,
        duplicates=frame.duplicated().sum(),
        duplicates_x=x.duplicated().sum(),
        duplicates_complete=x[full].duplicated().sum(),
        missing=sum(~full),
        all_missing=x.isna().all(axis=1).sum(),
        positive_missing=y[~full].sum(),
        chunks=len(chunks),
        series=serial,
        max_run=np.bincount(sequence)[1:].max(),
        continued=y[inner & np.roll(y, 1)].mean(),
        onset=y[inner & ~np.roll(y, 1)].mean(),
        speed_min=x.Speed_J2.min(),
    )
    for name, value in facts.items():
        close(audit[name], value, name)
    stats = read("fields.csv", index_col=0)
    assert_array_equal(stats.index, SIGNALS)
    close(stats.to_numpy(), x.describe().T.to_numpy(), "Signal statistics")
    require(split.groupby("cycle").part.nunique().max() == 1, "Split cycle")
    require(set(split.part) == set("CIT234"), "Unexpected partition")
    require(split.groupby("part").y.nunique().min() == 2, "Single-class partition")
    early = counts.drop(index=list(external))
    strata = np.digitize(early.to_numpy(), [1, 3, 9])
    require(len(external) > 0 and len(counts) == 240, "Group count")
    verify_folds(split, early, strata, 2404, "part", "CI234")
    dev = split.part.isin(list("234"))
    eligible = counts.loc[sorted(set(g[dev]))]
    for code in (313, 617):
        verify_folds(split, eligible, eligible > 0, code, str(code), [1, 2, 3])
        require((split.loc[~dev, str(code)] == 0).all(), "External rows in repeated CV")
    groups = read("groups.csv", index_col="cycle")
    assert_array_equal(groups.index, counts.index)
    assert_array_equal(groups.positives, counts)
    assert_array_equal(groups.rows, frame.groupby("cycle").size())
    assert_array_equal(groups.part, split.groupby("cycle").part.first())
    close(groups.temp, frame.groupby("cycle").Temperature_T0.median())
    for field, mode in (("t0", "min"), ("t1", "max")):
        actual = pd.to_datetime(groups[field], utc=True, format="ISO8601")
        assert_array_equal(actual, date.groupby(frame.cycle).agg(mode))
    print(f"Inputs verified: {len(frame)} rows, {len(counts)} groups, {serial} series.")
    return x.to_numpy(), split


def verify_folds(split, groups, strata, seed, column, labels):
    generator = StratifiedKFold(len(labels), shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class.*")
        for code, (_, idx) in zip(labels, generator.split(groups, strata)):
            expected = split.cycle.isin(groups.index[idx])
            assert_array_equal(
                split[column] == code, expected, err_msg=f"{seed}/{code}"
            )
            require(
                split.y[expected].nunique() == 2, f"Single-class fold {seed}/{code}"
            )


def verify_history(fits, configs, lock):
    """Replay the stopping rule and check the number of gradients and weights."""
    require(not fits.duplicated(KEY).any() and (fits.seconds > 0).all(), "Fit records")
    lookup = fits.set_index(KEY)
    history = read("history.csv.gz")
    all_configs = dict(configs)
    all_configs.update({"refit_" + k: v["config"] for k, v in lock["models"].items()})
    for key in ("circle", "permuted"):
        all_configs[key] = dict(configs["base"], activation="tanh")
    expected = {key for key in lookup.index if all_configs[key[0]]["model"] == "MLP"}
    for key, rows in history.groupby(KEY, sort=False):
        expected.remove(key)
        name, fold, seed = key
        entry = lookup.loc[key]
        spec = all_configs[name]
        depth, width = spec["depth"], spec["width"]
        params = (entry.dim + 1) * width + (depth - 1) * (width + 1) * width + width + 1
        require(entry.params == params, f"Parameter count {key}")
        assert_array_equal(rows.epoch, np.arange(1, entry.epochs + 1))
        cols = [
            f"{what}{i}" for i in range(1, depth + 2) for what in ("grad", "weight")
        ]
        found = rows[["train_loss"] + cols].to_numpy()
        require(
            np.isfinite(found).all() and (found >= 0).all(),
            f"Missing diagnostics {key}",
        )
        if fold == 0:
            chosen = len(rows)
            require(rows.val_loss.isna().all(), "Unexpected validation in refit")
        else:
            best, chosen = math.inf, 0
            require(np.isfinite(rows.val_loss).all(), f"Validation loss {key}")
            for epoch, error in enumerate(rows.val_loss, 1):
                if best - error > 1e-5:
                    best, chosen = error, epoch
                if epoch - chosen == 12:
                    break
            require(len(rows) == min(chosen + 12, 100), f"Stopping time {key}")
        require(chosen == entry.chosen, f"Selected epoch {key}")
        assert_array_equal(rows.best, rows.epoch == chosen)
    require(not expected, f"Missing histories {expected}")
    ctrl = read("controls.csv")
    require(len(ctrl) == 20, "Synthetic control count")
    for case in ("circle", "permuted"):
        for family in ("Prior", "MLP"):
            vals = ctrl[(ctrl.config == case) & (ctrl.model == family)].sort_values(
                "seed"
            )
            assert_array_equal(vals.seed, SEEDS)
            if family == "Prior":
                close(vals.auc, 0.5)
            else:
                close(vals.ap, [lookup.loc[(case, -1, seed), "ap"] for seed in SEEDS])
    print(f"Training logs verified: {len(fits)} fits and {len(history)} epochs.")


def verify_development(split, fits, configs, lock):
    """Check that every development score is out of group and re-rank the search."""
    labels = split[split.part.isin(list("234"))].set_index("Num")
    rank = indexed("ranking.csv", "config")
    require(set(rank.index) == set(configs), "Configuration list")
    preds = read("dev_predictions.csv.gz")
    require(set(preds.config) == set(configs), "Missing development predictions")
    require(preds.score.between(0, 1).all(), "Invalid development scores")
    seeds = fits.groupby(["config", "fold"]).seed.agg(list)
    for name, block in preds.groupby("config", sort=False):
        row = rank.loc[name]
        column = name.rsplit("_", 1)[-1]
        column = column if column in ("313", "617") else "part"
        assert_array_equal(np.sort(block.Num), labels.index)
        target = labels.loc[block.Num]
        assert_array_equal(block.fold, target[column].astype(int))
        assert_array_equal(block.y, target.y)
        scores = []
        for f, sub in block.groupby("fold"):
            assert_array_equal(sorted(seeds.loc[(name, f)]), SEEDS[: int(row.seeds)])
            scores.append(metrics.average_precision_score(sub.y, sub.score))
        close(
            [row.ap, row.minimum, row.maximum],
            [np.mean(scores), min(scores), max(scores)],
            name,
        )
    selection = metadata("selection.json")
    for family, race in selection["race"].items():
        for name, value in race.items():
            tag = "race_" + name
            require(rank.loc[tag, "seeds"] == 5 and configs[tag] == configs[name], tag)
            close(value, rank.loc[tag, "ap"], tag)
        chosen = max(race, key=race.get)
        require(chosen == selection["winners"][family], f"Selection {family}")
        require(
            configs[chosen] == lock["models"][family]["config"],
            f"Locked model {family}",
        )
    screen = read("screen.csv")
    columns = ["width", "depth", "activation", "optimizer", "lr", "batch", "l2"]
    require(set(screen.factor) == set(columns), "Single-factor coverage")
    for (field, level, tag), sub in screen.groupby(["factor", "level", "config"]):
        value = level if field in ("activation", "optimizer") else float(level)
        require(
            configs[tag] == dict(configs["base"], **{field: value}),
            f"Changed controls {tag}",
        )
        pd.testing.assert_frame_equal(
            sub[fits.columns].reset_index(drop=True),
            fits[fits.config == tag].reset_index(drop=True),
        )
    print(
        f"Group validation verified: {len(rank)} configurations, {len(preds)} scores."
    )
    return preds


def verify_freeze():
    lock = metadata("freeze.json")
    expected = (ROOT / "freeze.sha256").read_text().split()[0]
    require(
        hashlib.sha256((ROOT / "freeze.json").read_bytes()).hexdigest() == expected,
        "Frozen file digest",
    )
    weights = set(str(f) for f in (ROOT / "weights").glob("*"))
    require(weights <= set(lock["files"]), "Weights not covered by freeze")
    for name, checksum in lock["files"].items():
        require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == checksum, name)
    require(set(lock["models"]) == set(FAMILIES), "Missing final models")
    for model in lock["models"].values():
        assert_array_equal(model["seeds"], SEEDS)
    return lock


def verify_pipe(pipe, train, config):
    """Moments of the actual training set, including the derived coordinates."""
    imputer, mapping, scaler, damping = pipe.steps
    require(imputer[1].strategy == "median", "Imputation method")
    medians = np.nanmedian(train, axis=0)
    close(imputer[1].statistics_, medians, "Train medians")
    require(
        mapping[1].kw_args == damping[1].kw_args == {"mode": config["features"]},
        "Unexpected feature mapping",
    )
    raw = mapping[1].transform(np.where(np.isnan(train), medians, train))
    require(scaler[1].n_samples_seen_ == len(train), "Number of fitted observations")
    close(scaler[1].mean_, raw.mean(axis=0), "Train means")
    sd = raw.std(axis=0)
    close(scaler[1].scale_, np.where(sd > 0, sd, 1), "Train scales")


def check_cutoff(negatives, budget, threshold):
    if budget == "half":
        require(threshold == 0.5, "Nominal threshold")
        return
    n = math.floor(len(negatives) * float(budget))
    boundary = sorted(negatives, reverse=True)[n]
    require(math.nextafter(boundary, math.inf) == threshold, f"Threshold {budget}")
    require(
        np.sum(negatives >= threshold) <= n, f"Exceeded calibration budget {budget}"
    )


def verify_weights(x, split, fits, lock, dev):
    """Restore both held-out fold models and the refits on D."""
    probs = read("predictions.csv")
    members = read("members.csv.gz")
    pd.testing.assert_frame_equal(split, probs[split.columns], check_exact=True)
    pd.testing.assert_frame_equal(
        split[["Num", "part", "y"]], members.iloc[:, :3], check_exact=True
    )
    development = split.part.isin(list("234")).to_numpy()
    negatives = ((split.part == "C") & (split.y == 0)).to_numpy()
    require(split.y[development].mean() == lock["prior"], "Incorrect baseline prior")
    close(probs.Prior, lock["prior"])
    require(members.iloc[:, 3:].shape[1] == len(FAMILIES) * len(SEEDS), "Member count")
    for model, spec in lock["models"].items():
        name = "finalist" if model == "MLP" else "cv_" + model
        config = spec["config"]
        saved = dev[dev.config == name]
        stats = fits[fits.config == name]
        for fold in (2, 3, 4):
            val = (split.part == str(fold)).to_numpy()
            train = x[development & ~val]
            ensemble = []
            for seed in SEEDS:
                net, pipe = restore(f"{name}_{fold}_{seed}", config, spec["dim"], seed)
                verify_pipe(pipe, train, config)
                p = score(net, pipe.transform(x[val]))
                rec = stats.loc[(stats.fold == fold) & (stats.seed == seed)].iloc[0]
                close(metrics.average_precision_score(split.y[val], p), rec.ap, name)
                ensemble.append(p)
            block = saved[saved.fold == fold]
            assert_array_equal(split.Num[val], block.Num)
            close(np.mean(ensemble, axis=0), block.score, name)
        refit = fits[fits.config == "refit_" + model].sort_values("seed")
        assert_array_equal(refit.seed, SEEDS)
        assert_array_equal(refit.epochs, spec["epochs"])
        if config["model"] == "MLP":
            assert_array_equal(refit.epochs, stats.groupby("seed").chosen.median())
        for seed in SEEDS:
            member = f"{model}_{seed}"
            net, pipe = restore(member, config, spec["dim"], seed)
            verify_pipe(pipe, x[development], config)
            for part in "234CIT":
                mask = (split.part == part).to_numpy()
                p = score(net, pipe.transform(x[mask]))
                close(p, members.loc[mask, member], f"{member} / {part}")
            check_cutoff(
                members.loc[negatives, member].to_numpy(),
                "0.02",
                spec["individual"][str(seed)],
            )
        average = np.mean([members[f"{model}_{s}"].to_numpy() for s in SEEDS], axis=0)
        assert_array_equal(probs[model], average)
        require(probs[model].between(0, 1).all(), "Invalid probability")
        require(
            set(spec["thresholds"]) == {"0.005", "0.01", "0.02", "0.05", "0.1", "half"},
            "Missing threshold",
        )
        for budget, threshold in spec["thresholds"].items():
            check_cutoff(average[negatives], budget, threshold)
    print(
        "Fold weights, refits, preprocessing, member scores and calibration verified."
    )
    return probs, members


def verify_outcome(rows, p, threshold, saved):
    require(saved.threshold == threshold, "Threshold changed after calibration")
    y = rows.y.to_numpy()
    a = p >= threshold
    tn, fp, fn, tp = metrics.confusion_matrix(y, a, labels=[0, 1]).ravel()
    fpr, tpr, _ = metrics.roc_curve(y, p, drop_intermediate=False)
    detected = a & (y == 1)
    groups = set(rows.cycle[y == 1])
    runs = set(rows.series[y == 1])
    values = dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=metrics.precision_score(y, a, zero_division=0),
        recall=metrics.recall_score(y, a),
        fpr=fp / (tn + fp),
        ba=metrics.balanced_accuracy_score(y, a),
        f1=metrics.f1_score(y, a, average="macro"),
        auc=metrics.roc_auc_score(y, p),
        ap=metrics.average_precision_score(y, p),
        at2=max(tpr[fpr <= 0.02]),
        cycles_hit=len(set(rows.cycle[detected])),
        cycles_false=len(set(rows.cycle[a]) - groups),
        runs_hit=len(set(rows.series[detected])),
        positive_groups=len(groups),
        negative_groups=rows.cycle.nunique() - len(groups),
        runs=len(runs),
    )
    close([getattr(saved, k) for k in values], list(values.values()), str(saved))


def bootstrap(rows, p, threshold, draws):
    """Use only the distinct positive score levels and exact per-cycle counts."""
    y = rows.y.to_numpy(dtype=bool)
    ids = rows.cycle.to_numpy()
    levels = np.unique(p[y])[::-1]

    def count(mask):
        # The last two columns hold the locked operating point and the class total.
        bounds = np.r_[levels, threshold, -np.inf]
        matrix = []
        for cycle in np.unique(ids):
            values = np.sort(p[mask & (ids == cycle)])
            matrix.append(len(values) - values.searchsorted(bounds))
        return draws @ np.asarray(matrix, dtype=float)

    hits, alarms = count(y), count(~y)
    positives, negatives = hits[:, -1], alarms[:, -1]
    tp, fp = hits[:, :-2], alarms[:, :-2]
    mass = np.diff(tp, axis=1, prepend=0)
    ap = np.sum(mass * tp / np.maximum(tp + fp, 1), axis=1) / positives
    top = np.max(np.where(50 * fp <= negatives[:, None], tp, 0), axis=1)
    return np.c_[
        ap, hits[:, -2] / positives, alarms[:, -2] / negatives, top / positives
    ]


def verify_intervals(replicates, row):
    cols = ("ap", "recall", "fpr", "at2")
    expected = [row[k + "_" + suffix] for suffix in ("lo", "hi") for k in cols]
    close(
        np.percentile(replicates, [2.5, 97.5], axis=0).ravel(),
        expected,
        "Cycle bootstrap",
    )


def verify_results(probs, members, lock):
    summary = indexed("metrics.csv", ["part", "model"])
    paired = indexed("paired.csv", ["part", "contrast"])
    thresholds = indexed("thresholds.csv", ["part", "model", "budget"])
    individual = indexed("individual.csv", ["part", "model", "seed"])
    require(
        (len(summary), len(paired), len(thresholds), len(individual))
        == (21, 15, 111, 90),
        "Wrong number of test rows",
    )
    for number, part in enumerate("CIT"):
        subset = probs.loc[probs.part == part]
        classes = subset.groupby("cycle").y.max().to_numpy()
        rng = np.random.default_rng(9024 + number)
        draws = np.zeros((2000, len(classes)))
        for flag in (0, 1):
            n = sum(classes == flag)
            draws[:, classes == flag] = rng.multinomial(n, [1 / n] * n, size=2000)
        distributions = {}
        for model in (*FAMILIES, "Prior"):
            spec = lock["models"].get(model, {"thresholds": {"0.02": 0.5}, "seeds": []})
            p = subset[model].to_numpy()
            key = (part, model)
            rule = spec["thresholds"]["0.02"]
            verify_outcome(subset, p, rule, summary.loc[key])
            distributions[model] = bootstrap(subset, p, rule, draws)
            verify_intervals(distributions[model], summary.loc[key])
            for budget, threshold in spec["thresholds"].items():
                verify_outcome(subset, p, threshold, thresholds.loc[(*key, budget)])
            for seed in spec["seeds"]:
                scores = members.loc[subset.index, f"{model}_{seed}"].to_numpy()
                verify_outcome(
                    subset,
                    scores,
                    spec["individual"][str(seed)],
                    individual.loc[(*key, seed)],
                )
        for rival in set(FAMILIES) - {"MLP"}:
            diff = distributions["MLP"] - distributions[rival]
            verify_intervals(diff, paired.loc[(part, "MLP-" + rival)])
    print(
        "C, I, T: row, cycle and series metrics, 2,000 resamples and paired intervals verified."
    )


def verify_diagnostics(x, split, lock):
    reps = read("null.csv")
    logs = read("null_history.csv.gz")
    assert_array_equal(reps.permutation, np.arange(9100, 9150))
    assert_array_equal(logs.groupby("permutation").epoch.max(), reps.epochs)
    assert_array_equal(logs.loc[logs.best.eq(1), "epoch"], reps.chosen)
    require(abs(reps.ba.mean() - 0.5) < 0.03, "Unexpected shuffled-label performance")
    controls = read("controls.csv")
    require(
        controls.query("model=='MLP' and config=='circle'").ba.min() > 0.95,
        "Synthetic control failed",
    )
    spec = lock["models"]["MLP"]
    training = x[split.part.isin(list("234"))]
    observed = indexed("masking.csv", ["part", "masked"])
    for part in "CIT":
        block = split[split.part == part]
        for tag, group in {
            "observed": [],
            "tool": [18],
            "currents": list(range(6)),
            "temperature": list(range(6, 12)),
            "speed": list(range(12, 18)),
        }.items():
            data = x[block.index].copy()
            if group:
                data[:, group] = np.nanmedian(training[:, group], axis=0)
            predictions = []
            for seed in SEEDS:
                net, pipe = restore(
                    "MLP_" + str(seed), spec["config"], spec["dim"], seed
                )
                predictions.append(score(net, pipe.transform(data)))
            verify_outcome(
                block,
                np.mean(predictions, axis=0),
                spec["thresholds"]["0.02"],
                observed.loc[(part, tag)],
            )
    print(
        "Synthetic controls, 50 additional permutations and 15 signal masks verified."
    )


def main():
    x, split = verify_inputs()
    lock = verify_freeze()
    fits, configs = read("fits.csv"), metadata("configs.json")
    verify_history(fits, configs, lock)
    dev = verify_development(split, fits, configs, lock)
    probs, members = verify_weights(x, split, fits, lock, dev)
    verify_results(probs, members, lock)
    verify_diagnostics(x, split, lock)


if __name__ == "__main__":
    main()
