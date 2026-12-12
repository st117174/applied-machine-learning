"""Compare saved additive Ridge forecasts on the fitted and count scales."""

import numpy as np
import pandas as pd

from controls import inverse, target
from data import OUT


def run():
    forecasts = pd.read_csv(OUT / "control_predictions.csv", float_precision="round_trip")
    scores = pd.read_csv(OUT / "control_metrics.csv").set_index(["model", "split"])
    frames = forecasts.set_index("row").groupby(["model", "split"])
    raw = frames.get_group(("raw", "cv")).sort_index()
    test = frames.get_group(("raw", "test")).sort_index()
    assert len(raw) == 796 and len(test) == 227 and raw.index.intersection(test.index).empty
    # Equal raw forecasts stay together, even at a quintile boundary.
    bins = pd.qcut(raw.prediction, 5, labels=False) + 1
    summaries, groups = [], []
    for scale in ("raw", "sqrt", "log"):
        cv = frames.get_group((scale, "cv")).sort_index()
        held = frames.get_group((scale, "test")).sort_index()
        alpha = scores.loc[(scale, "cv"), "alpha"]
        for split, frame, reference in [("cv", cv, raw), ("test", held, test)]:
            assert frame.index.is_unique and frame.y.equals(reference.y)
            assert np.isfinite(frame[["prediction", "z"]]).all().all()
            np.testing.assert_allclose(frame.prediction, inverse(scale, frame.z), atol=1e-14)
            score = scores.loc[(scale, split)]
            assert score.basis == "additive" and score.alpha == alpha and score.n == len(frame)
            error = frame.prediction - frame.y
            np.testing.assert_allclose(
                [error.abs().mean(), np.sqrt((error**2).mean()), (frame.prediction < 0).mean()],
                [score.mae, score.rmse, score.negative],
                atol=1e-13,
            )

        residuals = cv.assign(
            bin=bins,
            raw=raw.prediction,
            negative=cv.z < 0,
            residual=target(scale, cv.y) - cv.z,
            count_residual=cv.y - cv.prediction,
        )
        # Pandas group variance uses n - 1 degrees of freedom.
        table = residuals.groupby("bin", as_index=False).agg(
            n=("y", "size"),
            raw_min=("raw", "min"),
            raw_max=("raw", "max"),
            mean_y=("y", "mean"),
            variance_y=("y", "var"),
            negative_z=("negative", "sum"),
            mean_residual=("residual", "mean"),
            variance_residual=("residual", "var"),
            mean_count_residual=("count_residual", "mean"),
            variance_count_residual=("count_residual", "var"),
        )
        table.insert(0, "scale", scale)
        assert len(table) == 5 and table.n.sum() == len(cv)
        assert table.negative_z.sum() == (cv.z < 0).sum()
        assert (table.raw_max.to_numpy()[:-1] < table.raw_min.to_numpy()[1:]).all()
        variances = table[["variance_residual", "variance_count_residual"]]
        assert (variances > 0).all().all()
        ratios = variances.max() / variances.min()
        groups.append(table)

        active = held.y > 0
        absolute = (held.y - held.prediction).abs()
        summaries.append(
            dict(
                scale=scale,
                alpha=alpha,
                cv_n=len(cv),
                negative_z=(cv.z < 0).sum(),
                variance_ratio=ratios.variance_residual,
                count_variance_ratio=ratios.variance_count_residual,
                test_n=len(held),
                test_negative_z=(held.z < 0).sum(),
                test_negative=(held.prediction < 0).sum(),
                test_zero=(~active).sum(),
                test_active=active.sum(),
                mae_zero=absolute[~active].mean(),
                mae_active=absolute[active].mean(),
            )
        )
    pd.DataFrame(summaries).to_csv(OUT / "scales.csv", index=False)
    pd.concat(groups).to_csv(OUT / "scale_bins.csv", index=False)


if __name__ == "__main__":
    run()
