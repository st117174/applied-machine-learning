"""Predict the 24-hour C-class count for the ten codes in the UCI dictionary."""

import argparse
import json

import joblib
import pandas as pd

from compare import load_procedure
from data import CATEGORIES, FIELDS, OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs=10, help=", ".join(FIELDS))
    parser.add_argument(
        "--method",
        choices=["selected", "original", "weighted", "direct"],
        default="selected",
        help="Select by training validation, or inspect a fixed comparison procedure",
    )
    parser.add_argument(
        "--details", action="store_true", help="Include the occurrence and excess forecasts"
    )
    args = parser.parse_args()
    for feature, code, levels in zip(FIELDS, args.codes, CATEGORIES, strict=True):
        if code not in levels:
            parser.error(f"{feature}: expected one of {levels}")
    x = pd.DataFrame([args.codes], columns=FIELDS)
    name, weighted = load_procedure()
    if args.method != "selected":
        name = args.method
    model = joblib.load(OUT / "model.joblib") if name == "original" else weighted
    first, extra, direct = model.components(x)[0]
    value = direct if name == "direct" else first + extra
    if args.details:
        output = dict(procedure=name, expected_count=value)
        if name != "direct":
            output.update(event_probability=first, expected_excess=extra)
        print(json.dumps(output, indent=2))
    else:
        print(f"{value:.6f}")


if __name__ == "__main__":
    main()
