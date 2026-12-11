from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def dataset():
    file = ROOT / "data/dataset_02052023.xlsx"
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "f0f10917de9056908a82cec1aa459ddf9da2d2db70d269b128f99241c8796091"
    )
    df = pd.read_excel(file)
    df.columns = df.columns.str.strip()
    df.Timestamp = pd.to_datetime(df.Timestamp.str.strip('"'), format="ISO8601")
    assert df.Timestamp.is_monotonic_increasing
    names = (
        [f"Current_J{i}" for i in range(6)]
        + ["Temperature_T0"]
        + [f"Temperature_J{i}" for i in range(1, 6)]
        + [f"Speed_J{i}" for i in range(6)]
        + ["Tool_current"]
    )
    cycles = df.cycle.unique()
    train, valid, test = np.split(np.random.default_rng(424).permutation(cycles[:192]), [128, 160])
    blocks = {
        k: np.flatnonzero(df.cycle.isin(v))
        for k, v in zip(["train", "valid", "test", "late"], [train, valid, test, cycles[192:]])
    }
    assert min(blocks["late"]) > max(
        np.concatenate([train_idx for k, train_idx in blocks.items() if k != "late"])
    )
    return df, df[names], df.grip_lost.astype(int).to_numpy(), blocks


def extend(x):
    return np.column_stack([x, np.sqrt(np.mean(x[:, :6] ** 2, axis=1))])


def features(x, train, extra):
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(extend if extra else None),
        StandardScaler(),
    )
    pipe.fit(x.iloc[train])
    return pipe.transform(x), pipe
