"""Profile-wise squared-error decomposition and paired comparisons for 1978."""

import numpy as np
import pandas as pd

from data import FIELDS, OUT, read_data

MODELS = (
    "mean",
    "zero",
    "sum_model",
    "positive",
    "average_old",
    "morphology",
    "partial_pooling",
    "poisson_identity",
    "selected_extension",
)
DRAWS = 10_000
SEED = 117174


def split_error(y, groups, prediction):
    """Average over repetitions, retaining a single copy of each original outcome."""
    n = np.bincount(groups)
    means = np.bincount(groups, weights=y) / n
    within = ((y - means[groups]) ** 2).mean()
    deviation = ((means[groups] - prediction) ** 2).mean()
    mse = ((y - prediction) ** 2).mean()
    np.testing.assert_allclose(within + deviation, mse, rtol=1e-12)
    return {"within_mse": within, "profile_mse": deviation, "within_share": within / mse}


def scores(y, prediction):
    error = prediction - y
    mse = np.mean(error**2)
    return {
        "rmse": np.sqrt(mse),
        "mae": np.abs(error).mean(),
        "r2": 1 - mse / np.var(y),
        "mae_zero": np.abs(error[:, y == 0]).mean(),
        "mae_active": np.abs(error[:, y > 0]).mean(),
        "mae_multiple": np.abs(error[:, y >= 2]).mean(),
        "forecast_multiple": prediction[:, y >= 2].mean(),
        "observed_multiple": y[y >= 2].mean(),
        "multiple_share": (error[:, y >= 2] ** 2).sum() / (error**2).sum(),
    }


def compare(frame, predictions):
    y = frame.C.to_numpy(float)
    names, groups, sizes = np.unique(
        frame[FIELDS].agg("|".join, axis=1), return_inverse=True, return_counts=True
    )
    draws = np.random.default_rng(SEED).integers(len(names), size=(DRAWS, len(names)))
    total = sizes[draws].sum(axis=1)
    ordered = predictions.sort_values(["repeat", "row"]).assign(zero=0.0)
    repeats = ordered["repeat"].nunique()
    np.testing.assert_array_equal(ordered.row, np.tile(np.arange(1, len(y) + 1), repeats))
    np.testing.assert_array_equal(ordered.y, np.tile(y, repeats))

    def resample(error):
        # A draw includes every row of the profile in all repetitions.
        per_profile = np.bincount(groups, weights=error.mean(axis=0))
        return per_profile[draws].sum(axis=1) / total

    baseline = ordered.positive.to_numpy().reshape(repeats, len(y)) - y
    base_rmse = np.sqrt(resample(baseline**2))
    base_mae = resample(abs(baseline))
    base_score = np.sqrt((baseline**2).mean())
    summaries, runs = [], []
    for model in MODELS:
        forecast = ordered[model].to_numpy().reshape(repeats, len(y))
        error = forecast - y
        score = scores(y, forecast)
        lo, hi = np.quantile(np.sqrt(resample(error**2)) - base_rmse, [0.025, 0.975])
        left, right = np.quantile(resample(abs(error)) - base_mae, [0.025, 0.975])
        summaries.append(
            dict(
                model=model,
                n=len(y),
                profiles=len(names),
                repeats=repeats,
                **score,
                **split_error(y, groups, forecast),
                delta_rmse=score["rmse"] - base_score,
                rmse_low=lo,
                rmse_high=hi,
                delta_mae=score["mae"] - abs(baseline).mean(),
                mae_low=left,
                mae_high=right,
            )
        )
        for r, pred in enumerate(forecast):
            runs.append(dict(model=model, repeat=r, **scores(y, pred[None, :])))
    return pd.DataFrame(summaries), pd.DataFrame(runs)


def main():
    data = read_data()
    observed = data.assign(profile=data[FIELDS].agg("|".join, axis=1))
    by_profile = observed.groupby("profile").C
    table = by_profile.agg(["size", "nunique", "min", "max", "mean"])
    table["within_sse"] = (
        (observed.C - by_profile.transform("mean")).pow(2).groupby(observed.profile).sum()
    )
    table.to_csv(OUT / "profile_counts.csv")
    pred = pd.read_csv(OUT / "validation_predictions.csv", float_precision="round_trip")
    summary, runs = compare(data, pred)
    summary.to_csv(OUT / "validation_metrics.csv", index=False)
    runs.to_csv(OUT / "validation_repeats.csv", index=False)
    print(summary[["model", "rmse", "mae", "r2", "within_share"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
