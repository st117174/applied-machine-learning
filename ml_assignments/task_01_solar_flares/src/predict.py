"""Predict future C-class counts for one documented UCI feature vector."""
import argparse
import joblib
import pandas as pd

from data import FIELDS, OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", nargs=10, help=", ".join(FIELDS))
    args = parser.parse_args()
    model = joblib.load(OUT / "model.joblib")
    print(f"{model.predict(pd.DataFrame([args.codes], columns=FIELDS))[0]:.6f}")


if __name__ == "__main__":
    main()
