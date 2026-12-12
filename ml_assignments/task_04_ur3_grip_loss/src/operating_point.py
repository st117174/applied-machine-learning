"""Calibration audit for a revised alarm policy, using only calibration cycles."""

import numpy as np
import pandas as pd

PRIMARY = "0.005"
REFERENCE = "0.02"
REVIEW = "0.05"
CANDIDATES = (PRIMARY, "0.01", REFERENCE)


def summary(frame, scores, threshold):
    y = frame.y.to_numpy(dtype=bool)
    active = scores >= threshold
    detected = frame[active & y]
    negative = set(frame.cycle) - set(frame.loc[y, "cycle"])
    return dict(
        tp=int((active & y).sum()),
        fp=int((active & ~y).sum()),
        fn=int((~active & y).sum()),
        tn=int((~active & ~y).sum()),
        cycles_hit=detected.cycle.nunique(),
        runs_hit=detected.series.nunique(),
        cycles_false=len(set(frame.loc[active, "cycle"]) & negative),
        positive_cycles=frame.loc[y, "cycle"].nunique(),
        runs=frame.loc[y, "series"].nunique(),
        negative_cycles=len(negative),
    )


def audit(calibration, thresholds, folder):
    """Compare frozen cutoffs and separately cross-fit each cutoff by cycle."""
    from freeze import cutpoints

    rows, folds = [], []
    for stage, frame in calibration.items():
        assert frame.part.eq("C").all()
        scores = frame.Mix.to_numpy()
        y = frame.y.to_numpy()
        cut = cutpoints(scores, y)
        assert cut == thresholds[stage]
        excluded = {key: np.full(len(frame), np.nan) for key in cut}
        for cycle in frame.cycle.unique():
            held = frame.cycle.eq(cycle).to_numpy()
            bounds = cutpoints(scores[~held], y[~held])
            for budget, value in bounds.items():
                excluded[budget][held] = value
                folds.append(
                    dict(stage=stage, cycle=cycle, budget=budget, threshold=value)
                )
        reference = summary(frame, scores, cut[REFERENCE])
        choices = []
        for budget, threshold in cut.items():
            direct = summary(frame, scores, threshold)
            if budget in CANDIDATES and all(
                direct[key] == reference[key] for key in ("cycles_hit", "runs_hit")
            ):
                choices.append((direct["fp"], float(budget), budget))
            assert np.isfinite(excluded[budget]).all()
            for method, point, counts in [
                ("calibration", threshold, direct),
                ("held_cycle", np.nan, summary(frame, scores, excluded[budget])),
            ]:
                rows.append(
                    dict(
                        stage=stage,
                        method=method,
                        budget=budget,
                        threshold=point,
                        **counts,
                    )
                )
        # A change in the calibration result requires a new documented decision.
        if min(choices)[2] != PRIMARY:
            raise ValueError(
                f"{stage}: revised limit no longer supported by calibration"
            )
    pd.DataFrame(rows).to_csv(folder / "calibration.csv", index=False)
    pd.DataFrame(folds).to_csv(folder / "cycle_cutoffs.csv", index=False)
