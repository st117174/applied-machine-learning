"""Observed flare counts, their two components and variation within profiles."""

import numpy as np
import pandas as pd

from data import FIELDS, OUT, ROOT, C, partitions, read_data

COMPONENTS = ("count", "occurrence", "excess")


def responses(data, profiles):
    """Keep the excess per observation, including zeros on inactive days."""
    return data.assign(
        profile=profiles,
        count=data.C,
        occurrence=(data.C > 0).astype(int),
        excess=(data.C - 1).clip(lower=0),
    )


def hypotheses(train):
    """Contrast row means using the same profile draws for all six estimates."""
    groups = train.groupby("profile", sort=True)
    codes = groups[["zurich", "previous"]].first()
    contrasts = {
        "H1": codes.zurich.isin(["D", "E", "F"]).to_numpy(),
        "H2": codes.previous.isin(["2", "3"]).to_numpy(),
    }
    # Each selected profile contributes all its rows, with multiplicity.
    totals = np.column_stack((groups.size(), groups[list(COMPONENTS)].sum()))
    rng = np.random.default_rng(C["seed"])
    draws = rng.integers(len(codes), size=(C["hypothesis_bootstrap"], len(codes)))
    rows = []
    for label, exposed in contrasts.items():
        a = totals * exposed[:, None]
        b = totals - a
        left, right = a.sum(axis=0), b.sum(axis=0)
        m1, m0 = left[1:] / left[0], right[1:] / right[0]
        one, zero = a[draws].sum(axis=1), b[draws].sum(axis=1)
        if (one[:, 0] == 0).any() or (zero[:, 0] == 0).any():
            raise ValueError(f"{label} has an empty group in a bootstrap sample")
        delta = one[:, 1:] / one[:, :1] - zero[:, 1:] / zero[:, :1]
        low, high = np.quantile(delta, [0.025, 0.975], axis=0)
        for j, component in enumerate(COMPONENTS):
            rows.append(
                {
                    "hypothesis": label,
                    "component": component,
                    "n1": left[0],
                    "n0": right[0],
                    "profiles1": exposed.sum(),
                    "profiles0": (~exposed).sum(),
                    "mean1": m1[j],
                    "mean0": m0[j],
                    "difference": m1[j] - m0[j],
                    "low": low[j],
                    "high": high[j],
                    "draws": len(draws),
                }
            )
    return pd.DataFrame(rows)


def profile_noise(frame, split):
    """Empirical error bounds for deterministic functions of the ten codes.

    The means use outcomes from the same split. They are descriptive bounds
    on these rows only and cannot serve as forecasts for unseen profiles.
    """
    grouped = frame.groupby("profile")
    size = grouped.size()
    weights = size - 1
    rows = []
    for component in COMPONENTS:
        y = frame[component]
        group = grouped[component]
        means = group.mean()
        within = ((y - group.transform("mean")) ** 2).sum()
        between = (size * (means - y.mean()) ** 2).sum()
        total = ((y - y.mean()) ** 2).sum()
        rows.append(
            {
                "split": split,
                "component": component,
                "n": len(y),
                "profiles": len(size),
                "repeated": (size > 1).sum(),
                "conflicting": (group.nunique() > 1).sum(),
                "conflicting_rows": size[group.nunique() > 1].sum(),
                "mean": y.mean(),
                "within_sse": within,
                "between_sse": between,
                "total_sse": total,
                "min_rmse": np.sqrt(within / len(y)),
                "max_r2": between / total if total else np.nan,
                "pooled_variance": within / weights.sum() if weights.sum() else np.nan,
                "weighted_mean": np.average(means, weights=weights) if weights.sum() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def class_spread(train):
    """Sample variances refer to the untransformed daily count."""
    return train.groupby("zurich", as_index=False).agg(
        n=("C", "size"),
        profiles=("profile", "nunique"),
        active=("occurrence", "sum"),
        multiple=("C", lambda y: (y >= 2).sum()),
        mean=("C", "mean"),
        variance=("C", "var"),
        maximum=("C", "max"),
        occurrence=("occurrence", "mean"),
        excess=("excess", "mean"),
    )


def quality(data):
    """Check original 1978 records. Row numbers exclude the header."""
    profiles = data.groupby(FIELDS).C
    counts = {
        "records": len(data),
        "distinct_records": len(data.drop_duplicates()),
        "profiles": profiles.ngroups,
        "repeated_profiles": (profiles.size() > 1).sum(),
        "conflicting_profiles": (profiles.nunique() > 1).sum(),
    }
    rows = [(label, n, None, None) for label, n in counts.items()]

    def add(check, mask, documented=None):
        hits = np.flatnonzero(mask)
        first = int(hits[0]) + 1 if hits.size else None
        rows.append((check, hits.size, documented, first))

    add("missing_fields", data.isna().any(axis=1))
    add("zero_input_code", data[FIELDS].eq("0").any(axis=1))
    add("duplicate_records", data.duplicated())
    add("duplicate_profile_and_C", data.duplicated(FIELDS + ["C"]))
    add("repeated_profile_rows", data.duplicated(FIELDS))
    add("spot_area_1", data.spot_area == "1")
    add("B_largest_S", (data.zurich == "B") & (data.largest == "S"))
    add("history_no_pass_yes", (data.historical == "2") & (data.this_pass == "1"))
    add("C_zero_with_M_or_X", (data.C == 0) & ((data.M + data.X) > 0))
    # The final table in the source dictionary describes the 1978 sample.
    text = (ROOT / "data/flare.names").read_text(encoding="ascii")
    header, *body = text.rsplit("flare.data2:", 1)[1].strip().splitlines()
    levels = [int(x) for x in header.split()[:-1]]
    for line in body:
        name, _, *freq = line.split()
        field = name.split("-")[0]
        for k, expected in zip(levels, freq[:-1], strict=True):
            add(f"{field}_equals_{k}", data[field] == k, int(expected))
    return pd.DataFrame(rows, columns=["check", "count", "documented", "first_row"]).astype(
        {"documented": "Int64", "first_row": "Int64"}
    )


def run():
    data = read_data()
    profiles, train, test, transfer = partitions(data)
    frame = responses(data, profiles)
    parts = {"train": train, "test": test, "transfer": transfer, "full": np.arange(len(data))}
    bounds = pd.concat([profile_noise(frame.iloc[i], label) for label, i in parts.items()])
    OUT.mkdir(exist_ok=True)
    hypotheses(frame.iloc[train]).to_csv(OUT / "hypotheses.csv", index=False)
    class_spread(frame.iloc[train]).to_csv(OUT / "class_spread.csv", index=False)
    bounds.to_csv(OUT / "profile_noise.csv", index=False)
    quality(data).to_csv(OUT / "profile_quality.csv", index=False)


if __name__ == "__main__":
    run()
