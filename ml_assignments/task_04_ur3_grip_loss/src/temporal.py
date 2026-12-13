"""Matched UR3 experiments with causal differences and frozen training schedules."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import assess
import check
import core
import ensemble
import verify_ensemble
from freeze import cutpoints
from operating_point import PRIMARY

OUT = core.R / "temporal"
WEIGHTS = OUT / "weights"
N = len(core.FIELDS)
WINDOWS = {"early": ("I", "T"), "updated": ("L",)}
LAGS = (0, 1, 2)


def differences(x, cycles, times):
    """Use raw endpoints, never allowing a gap or a cycle boundary in the path."""
    seconds = times.diff().dt.total_seconds()
    adjacent = (cycles.eq(cycles.shift()) & seconds.gt(0) & seconds.le(2)).to_numpy()
    two_steps = adjacent & np.r_[False, adjacent[:-1]]
    columns = [x]
    for lag, valid in ((1, adjacent), (2, two_steps)):
        delta = np.full(x.shape, np.nan, dtype=float)
        indices = np.flatnonzero(valid)
        delta[indices] = x[indices] - x[indices - lag]
        columns.append(delta)
    return np.column_stack(columns)


def pipeline(name, lag):
    branches = [("current", ensemble.transformer(name), slice(0, N))]
    for k in range(1, lag + 1):
        prep = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            FunctionTransformer(core.damp, kw_args={"mode": "damped"}),
        )
        branches.append((f"change{k}", prep, slice(N * k, N * (k + 1))))
    return ColumnTransformer(branches)


def data():
    assert (
        core.digest(ensemble.OUT / "freeze.json")
        == (ensemble.OUT / "freeze.sha256").read_text().split()[0]
    )
    spec = check.metadata("ensemble/freeze.json")
    assert spec["seeds"] == core.S and PRIMARY == "0.005"
    assert all(spec[stage]["alpha"] == 0.5 for stage in WINDOWS)
    assert all(spec["configs"][name] == ensemble.MODELS[name] for name in ("A", "B"))
    x, y, m = core.dataset()
    split = ensemble.partitions(m)
    pd.testing.assert_frame_equal(split, check.read("ensemble/split.csv"))
    matrix = differences(x, m.cycle, m.utc)
    return matrix, y, m, split, spec


def tag(stage, lag, name, seed):
    if lag:
        return WEIGHTS, f"{stage}_{lag}_{name}_{seed}"
    return ensemble.WEIGHTS, f"{stage}_{name}_{seed}"


def train():
    start = time.perf_counter()
    x, y, _, split, spec = data()
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    records, logs, thresholds = [], [], {}
    for stage in WINDOWS:
        tr = split[stage].eq("D").to_numpy()
        cal = split[stage].eq("C").to_numpy()
        thresholds[stage] = {"0": spec[stage]["thresholds"]["Mix"][PRIMARY]}
        for lag in (1, 2):
            xx = x[:, : N * (lag + 1)]
            components = []
            for name in ("A", "B"):
                pipe = pipeline(name, lag)
                a = pipe.fit_transform(xx[tr])
                z = pipe.transform(xx[cal])
                conf = spec[stage]["models"][name]
                assert a.shape[1] == conf["dim"] + N * lag
                scores = []
                for seed, epochs in zip(core.S, conf["epochs"], strict=True):
                    net, info, history = core.fit(
                        spec["configs"][name], a, y[tr], seed, epochs=epochs
                    )
                    folder, key = tag(stage, lag, name, seed)
                    core.retain(key, net, pipe, folder)
                    trial = dict(stage=stage, lag=lag, model=name, seed=seed)
                    records.append({**trial, **info})
                    logs.extend({**trial, **h} for h in history)
                    scores.append(core.score(net, z))
                components.append(np.mean(scores, axis=0))
            mix = ensemble.blend(*components, spec[stage]["alpha"])
            thresholds[stage][str(lag)] = cutpoints(mix, y[cal])[PRIMARY]
    pd.DataFrame(records).to_csv(OUT / "fits.csv", index=False)
    pd.DataFrame(logs).to_csv(OUT / "history.csv", index=False)
    files = [
        Path("TEMPORAL.md"),
        ensemble.OUT / "freeze.json",
        OUT / "fits.csv",
        OUT / "history.csv",
        *sorted(WEIGHTS.glob("*.pipe")),
        *sorted(WEIGHTS.glob("*.pt")),
    ]
    core.save(
        "temporal/freeze.json",
        dict(
            thresholds=thresholds,
            files={str(p): core.digest(p) for p in files},
            budget=PRIMARY,
            seconds=time.perf_counter() - start,
        ),
    )
    print("Frozen calibration thresholds", thresholds, flush=True)


def resamples(rows, part):
    groups = rows.groupby("cycle").y.max().to_numpy()
    rng = np.random.default_rng(2026 + "ITL".index(part))
    draws = np.zeros((2000, len(groups)), dtype=int)
    for label in (0, 1):
        n = int(np.sum(groups == label))
        draws[:, groups == label] = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    return draws


def verify_pipeline(pipe, x, lag, name):
    """Check all training-only imputation statistics and each transformation."""
    current = pipe.named_transformers_["current"] if lag else pipe
    verify_ensemble.verify_pipeline(current, x[:, :N], name)
    expected = [current.transform(x[:, :N])]
    for k in range(1, lag + 1):
        block = x[:, N * k : N * (k + 1)]
        median = np.nanmedian(block, axis=0)
        filled = np.where(np.isnan(block), median, block)
        imputer, scaler, _ = pipe.named_transformers_[f"change{k}"].steps
        assert imputer[1].strategy == "median"
        check.close(imputer[1].statistics_, median)
        check.close(scaler[1].mean_, filled.mean(axis=0))
        check.close(scaler[1].var_, filled.var(axis=0))
        z = (filled - scaler[1].mean_) / scaler[1].scale_
        z[:, 6:12] *= 0.05
        expected.append(z)
    check.close(pipe.transform(x), np.column_stack(expected), "Inputs by branch")


def verify_inputs(x, meta, split, spec):
    """Reconstruct valid histories using a sequential pass, without shifts."""
    cycles = meta.cycle.to_numpy()
    stamps = meta.utc.tolist()
    start = 0
    expected = np.full((len(x), 2 * N), np.nan)
    for i in range(len(x)):
        if i and (
            cycles[i] != cycles[i - 1]
            or not 0 < (stamps[i] - stamps[i - 1]).total_seconds() <= 2
        ):
            start = i
        for lag in (1, 2):
            if i - lag >= start:
                expected[i, (lag - 1) * N : lag * N] = x[i, :N] - x[i - lag, :N]
    np.testing.assert_array_equal(x[:, N:], expected)
    # A missing endpoint or a break invalidates a difference, even on a repeated cycle ID.
    q = np.tile(np.arange(7, dtype=float)[:, None], (1, N))
    q[2, 0] = np.nan
    times = pd.to_datetime(pd.Series([0, 2, 3, 6, 7, 8, 9]), unit="s", utc=True)
    observed = differences(q, pd.Series([1, 1, 1, 1, 2, 1, 1]), times)
    np.testing.assert_array_equal(
        np.isfinite(observed[:, N + 1]), [False, True, True, False, False, False, True]
    )
    np.testing.assert_array_equal(np.where(np.isfinite(observed[:, 2 * N + 1]))[0], [2])
    assert np.isnan(observed[2, N]) and np.isnan(observed[2, 2 * N])
    keys = ["stage", "lag", "model", "seed"]
    fits = check.indexed("temporal/fits.csv", keys)
    history = check.read("temporal/history.csv").groupby(keys)
    assert len(fits) == history.ngroups == 40
    for stage in WINDOWS:
        assert split.groupby("cycle")[stage].nunique().eq(1).all()
        for lag in (1, 2):
            for name in ("A", "B"):
                cfg = spec[stage]["models"][name]
                for seed, epochs in zip(core.S, cfg["epochs"], strict=True):
                    key = stage, lag, name, seed
                    record = fits.loc[key]
                    trial = history.get_group(key)
                    assert record.dim == cfg["dim"] + N * lag
                    assert record.chosen == record.epochs == epochs
                    np.testing.assert_array_equal(trial.epoch, np.arange(1, epochs + 1))
                    assert (
                        np.isfinite(trial.train_loss).all()
                        and trial.val_loss.isna().all()
                    )
                    assert trial.best.sum() == 1 and trial.best.iloc[-1] == 1


def evaluate(verify=False):
    x, y, meta, split, spec = data()
    lock = check.metadata("temporal/freeze.json")
    assert lock["budget"] == PRIMARY
    assert all(core.digest(p) == h for p, h in lock["files"].items())
    assert all(core.digest(p) == h for p, h in spec["files"].items())
    if verify:
        verify_inputs(x, meta, split, spec)
        original = check.read("ensemble/predictions.csv").set_index(["stage", "Num"])
    records, metrics, calibration = [], [], []
    for stage, tests in WINDOWS.items():
        tr = split[stage].eq("D").to_numpy()
        indices = {k: np.flatnonzero(split[stage].eq(k)) for k in ("C", *tests)}
        base_ap = {}
        for lag in LAGS:
            xx = x[:, : N * (lag + 1)]
            forecasts = {k: {} for k in indices}
            for name in ("A", "B"):
                dim = spec[stage]["models"][name]["dim"] + N * lag
                scores = {k: [] for k in indices}
                for seed in core.S:
                    folder, key = tag(stage, lag, name, seed)
                    net, pipe = core.restore(
                        key, spec["configs"][name], dim, seed, folder
                    )
                    if verify:
                        verify_pipeline(pipe, xx[tr], lag, name)
                    for part, idx in indices.items():
                        scores[part].append(core.score(net, pipe.transform(xx[idx])))
                for part in indices:
                    forecasts[part][name] = np.mean(scores[part], axis=0)
            threshold = lock["thresholds"][stage][str(lag)]
            for part, idx in indices.items():
                m = meta.iloc[idx]
                a, b = forecasts[part]["A"], forecasts[part]["B"]
                p = ensemble.blend(a, b, spec[stage]["alpha"])
                if verify and lag == 0:
                    old = original.loc[stage].loc[m.Num]
                    check.close(
                        np.column_stack([a, b, p]), old[["A", "B", "Mix"]].to_numpy()
                    )
                records.append(
                    m[["Num", "cycle", "y"]].assign(
                        stage=stage,
                        part=part,
                        lag=lag,
                        A=a,
                        B=b,
                        Mix=p,
                        alarm=p >= threshold,
                    )
                )
                row = dict(
                    stage=stage,
                    part=part,
                    lag=lag,
                    **assess.indicators(m, p, threshold),
                )
                check.verify_outcome(m, p, threshold, pd.Series(row))
                if part == "C":
                    check.check_cutoff(p[y[idx] == 0], PRIMARY, threshold)
                    calibration.append(row)
                    continue
                draws = resamples(m, part)
                ap = assess.bootstrap(m, p, threshold, draws)[:, 0]
                if verify:
                    check.close(
                        ap, check.bootstrap(m, p, threshold, draws)[:, 0], "AP by cycle"
                    )
                if not lag:
                    base_ap[part] = (row["ap"], ap)
                reference, base = base_ap[part]
                lo, hi = np.quantile(ap - base, [0.025, 0.975])
                metrics.append(
                    dict(**row, delta_ap=row["ap"] - reference, low=lo, high=hi)
                )
    outputs = {
        "metrics.csv": pd.DataFrame(metrics)
        .sort_values(["part", "lag"])
        .reset_index(drop=True),
        "calibration.csv": pd.DataFrame(calibration),
        "predictions.csv.gz": pd.concat(records, ignore_index=True),
    }
    for filename, table in outputs.items():
        if verify:
            pd.testing.assert_frame_equal(
                table, check.read("temporal/" + filename), rtol=0, atol=1e-12
            )
        else:
            compression = (
                {"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None
            )
            table.to_csv(OUT / filename, index=False, compression=compression)
    print(
        outputs["metrics.csv"][
            [
                "part",
                "lag",
                "ap",
                "tp",
                "fp",
                "cycles_hit",
                "runs_hit",
                "delta_ap",
                "low",
                "high",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("train", "evaluate", "check"), default="train", nargs="?"
    )
    step = parser.parse_args().step
    if step == "train":
        train()
    evaluate(verify=step == "check")
