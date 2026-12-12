"""Predict future C-class counts for one documented UCI feature vector."""

import argparse

import joblib
import pandas as pd

from data import FIELDS, OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs=10, help=", ".join(FIELDS))
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--previous", action="store_true", help="Use the expanded Elastic Net fit"
    )
    version.add_argument(
        "--original", action="store_true", help="Use the original additive fit"
    )
    args = parser.parse_args()
    name = "model" if args.original else "refined" if args.previous else "count"
    model = joblib.load(OUT / f"{name}.joblib")
    print(f"{model.predict(pd.DataFrame([args.codes], columns=FIELDS))[0]:.6f}")


if __name__ == "__main__":
    main()
