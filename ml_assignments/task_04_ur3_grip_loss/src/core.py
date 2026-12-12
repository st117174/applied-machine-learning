"""Data boundaries, feature maps, models and checkpointing."""

import copy
import hashlib
import io
import json
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn

R = Path("results")
W = R / "weights"
S = [11, 23, 37, 53, 71]
BASE = dict(
    model="MLP",
    features="raw",
    balance=0.0,
    width=32,
    depth=2,
    activation="ReLU",
    optimizer="Adam",
    lr=0.003,
    batch=64,
    l2=1e-4,
)
FIELDS = (
    [f"Current_J{i}" for i in range(6)]
    + ["Temperature_T0"]
    + [f"Temperature_J{i}" for i in range(1, 6)]
    + [f"Speed_J{i}" for i in range(6)]
    + ["Tool_current"]
)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(name, value):
    (R / name).write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.item(),
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def dataset(write=False):
    p = Path("data/ur3.zip")
    assert (
        digest(p) == "233334eeb5370e594ea621796ca2d693bd4980cc2bb24fa749b1b633a4993c8d"
    )
    with zipfile.ZipFile(p) as z:
        raw = z.read("dataset_02052023.xlsx")
    assert (
        hashlib.sha256(raw).hexdigest()
        == "f0f10917de9056908a82cec1aa459ddf9da2d2db70d269b128f99241c8796091"
    )
    f = pd.read_excel(io.BytesIO(raw))
    f.columns = f.columns.str.strip()
    t = pd.to_datetime(f.Timestamp.str.strip('"'), utc=True, format="ISO8601")
    g, y, x = f.cycle, f.grip_lost.astype(int), f[FIELDS]
    dt = t.diff().dt.total_seconds()
    assert len(f) == 7409 and t.is_unique and t.is_monotonic_increasing
    assert y.sum() == 243 and g.nunique() == 240 and not f.grip_lost.isna().any()
    late = g.isin(g.iloc[dt.idxmax() :])
    a = y[~late].groupby(g).sum()
    part = pd.Series("T", index=f.index)
    strata = np.select([a == 0, a <= 2, a <= 8], [0, 1, 2], default=3)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The least populated class.*")
        for label, (_, idx) in zip(
            "CI234",
            StratifiedKFold(5, shuffle=True, random_state=2404).split(a, strata),
        ):
            part.loc[g.isin(a.index[idx])] = label
    cont = g.eq(g.shift()) & dt.le(2)
    runs = (y.eq(1) & (~cont | y.shift().ne(1))).cumsum().where(y.eq(1), 0)
    meta = pd.DataFrame(
        dict(
            Num=f.Num,
            cycle=g,
            part=part,
            y=y,
            series=runs,
            utc=t,
            Temperature_T0=f.Temperature_T0,
            missing=x.isna().sum(axis=1),
        )
    )
    assert (
        meta.groupby("cycle").part.nunique().max() == 1
        and meta.groupby("part").y.nunique().min() == 2
    )
    d = meta[part.isin(list("234"))].groupby("cycle").y.max()
    for rs in [313, 617]:
        meta[str(rs)] = 0
        for j, (_, ids) in enumerate(
            StratifiedKFold(3, shuffle=True, random_state=rs).split(d, d), 1
        ):
            meta.loc[g.isin(d.index[ids]), str(rs)] = j
    if write:
        chunks = g[g.ne(g.shift())]
        audit = dict(
            rows=len(f),
            positive=y.sum(),
            groups=g.nunique(),
            marked=y.groupby(g).max().sum(),
            quoted=f.Timestamp.str.startswith('"').sum(),
            start=str(t.min()),
            end=str(t.max()),
            dt=dt.median(),
            dt_min=dt.min(),
            gap=dt.max(),
            gaps=(dt > 2).sum(),
            gap_row=dt.idxmax() + 1,
            duplicates=f.duplicated().sum(),
            duplicates_x=x.duplicated().sum(),
            duplicates_complete=x.dropna().duplicated().sum(),
            missing=x.isna().any(axis=1).sum(),
            all_missing=x.isna().all(axis=1).sum(),
            nans=x.isna().sum().to_dict(),
            positive_missing=y[x.isna().any(axis=1)].sum(),
            chunks=len(chunks),
            reused=chunks[chunks.duplicated()].tolist(),
            series=runs.max(),
            max_run=runs[runs > 0].value_counts().max(),
            continued=y[cont & y.shift().eq(1)].mean(),
            onset=y[cont & y.shift().eq(0)].mean(),
            speed_min=f.Speed_J2.min(),
        )
        save("audit.json", audit)
        meta.to_csv(R / "split.csv", index=False)
        x.describe().T.to_csv(R / "fields.csv")
        meta.groupby("cycle").agg(
            part=("part", "first"),
            rows=("y", "size"),
            positives=("y", "sum"),
            t0=("utc", "min"),
            t1=("utc", "max"),
            temp=("Temperature_T0", "median"),
        ).to_csv(R / "groups.csv")
    return x.to_numpy(), y.to_numpy(), meta


def physics(x, mode):
    if mode.startswith("omit_"):
        return np.delete(physics(x, mode[5:]), np.s_[6:12], axis=1)
    if mode == "raw":
        return x
    i, t, v, u = x[:, :6], x[:, 6:12], x[:, 12:18], x[:, 18:19]
    if mode == "cold":
        return np.c_[i, v, u]
    load = np.linalg.norm(i, axis=1, keepdims=True)
    motion = np.log1p(100 * np.linalg.norm(v, axis=1, keepdims=True))
    gate = expit((0.125 - u) / 0.008)
    av = np.arcsinh(v / 0.01)
    if mode == "load":
        return np.c_[x, load, motion]
    if mode == "gate":
        return np.c_[x, gate]
    if mode == "speed":
        return np.c_[x, av]
    mech = np.c_[load, motion, gate, gate * motion, gate * i, gate * v]
    if mode == "mechanics":
        return np.c_[x, mech]
    if mode == "aug":
        return np.c_[x, mech, av]
    if mode == "relative":
        return np.c_[i, t - t.mean(1, keepdims=True), v, u, mech, av]
    if mode == "damped":
        return np.c_[x, mech, av]
    if mode == "phase":
        return np.c_[x, mech, av, gate * av]
    if mode == "magnitude":
        return np.c_[
            x,
            mech,
            av,
            gate * av,
            np.abs(av),
            np.abs(i),
            gate * np.abs(av),
            gate * np.abs(i),
        ]
    if mode == "invariant":
        return np.c_[i, v, u, mech, av]
    raise ValueError(mode)


def damp(x, mode):
    if mode in ("damped", "phase", "magnitude"):
        x = x.copy()
        x[:, 6:12] *= 0.05
    return x


def pipeline(c):
    kw = dict(mode=c["features"])
    return make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(physics, kw_args=kw),
        StandardScaler(),
        FunctionTransformer(damp, kw_args=kw),
    )


def network(dim, c, seed):
    torch.manual_seed(seed)
    layers = []
    for _ in range(c["depth"]):
        layers.extend(
            [
                nn.Linear(dim, c["width"]),
                nn.ReLU() if c["activation"] == "ReLU" else nn.Tanh(),
            ]
        )
        if c.get("dropout", 0):
            layers.append(nn.Dropout(c["dropout"]))
        dim = c["width"]
    return nn.Sequential(*layers, nn.Linear(dim, 1))


def score(model, x):
    if isinstance(model, nn.Module):
        model.eval()
        with torch.no_grad():
            return (
                model(torch.tensor(x, dtype=torch.float32))
                .squeeze(1)
                .sigmoid()
                .numpy()
                .astype(float)
            )
    return model.predict_proba(x)[:, 1]


def fit(c, x, y, seed, valid=None, epochs=None):
    """X is already transformed by a pipeline fitted within this training fold."""
    tic = time.perf_counter()
    ratio = ((len(y) - sum(y)) / sum(y)) ** c["balance"]
    hist = []
    if c["model"] == "MLP":
        net = network(x.shape[1], c, seed)
        params = sum(w.numel() for w in net.parameters())
        opt = (torch.optim.Adam if c["optimizer"] == "Adam" else torch.optim.SGD)(
            net.parameters(),
            lr=c["lr"],
            weight_decay=c["l2"],
            **({"momentum": 0.9} if c["optimizer"] == "SGD" else {}),
        )
        X, Y = torch.Tensor(x), torch.Tensor(y).reshape(-1, 1)
        if valid is not None:
            V, Z = torch.Tensor(valid[0]), torch.Tensor(valid[1]).reshape(-1, 1)
        loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([ratio], dtype=torch.float32)
        )
        best, chosen = float("inf"), 0
        gen = torch.Generator().manual_seed(seed + 500)
        mats = [w for w in net.parameters() if w.ndim == 2]
        for epoch in range(1, (epochs or 100) + 1):
            net.train()
            norms = []
            for b in torch.randperm(len(Y), generator=gen).split(c["batch"]):
                opt.zero_grad(set_to_none=True)
                err = loss(net(X[b]), Y[b])
                err.backward()
                norms.append([w.grad.norm().item() for w in mats])
                opt.step()
            net.eval()
            with torch.no_grad():
                tr = loss(net(X), Y).item()
                va = loss(net(V), Z).item() if valid is not None else np.nan
                h = dict(epoch=epoch, train_loss=tr, val_loss=va, best=0)
                for j, (n, w) in enumerate(zip(np.mean(norms, axis=0), mats), 1):
                    h.update({f"grad{j}": n, f"weight{j}": w.norm().item()})
                hist.append(h)
            if not np.isfinite(tr):
                raise ArithmeticError((c, seed, epoch))
            if valid is not None:
                if va < best - 1e-5:
                    best, chosen, state = va, epoch, copy.deepcopy(net.state_dict())
                if epoch - chosen >= 12:
                    break
        if valid is not None:
            net.load_state_dict(state)
        else:
            chosen = epoch
        hist[chosen - 1]["best"] = 1
    else:
        weights = np.where(y == 1, ratio, 1.0)
        if c["model"] == "LR":
            net = LogisticRegression(
                alpha=1 / c["C"],
                solver="lbfgs",
                warm_start=True,
                random_state=seed,
                tol=1e-9,
                max_iter=12000,
            )
            net.coef_ = np.random.default_rng(seed).normal(0, 0.01, (1, x.shape[1]))
            net.intercept_ = np.zeros(1)
            params = x.shape[1] + 1
        else:
            net = HistGradientBoostingClassifier(
                max_iter=c["steps"],
                learning_rate=0.08,
                max_leaf_nodes=c["leaves"],
                min_samples_leaf=12,
                max_features=0.8,
                l2_regularization=c["l2"],
                early_stopping=False,
                random_state=seed,
            )
            params = 0
        net.fit(x, y, sample_weight=weights)
        chosen = epoch = int(net.n_iter_ if c["model"] == "HGB" else net.n_iter_[0])
    return (
        net,
        dict(
            seconds=time.perf_counter() - tic,
            params=params,
            epochs=epoch,
            chosen=chosen,
            dim=x.shape[1],
            ratio=ratio,
        ),
        hist,
    )


def retain(name, net, pipe, directory=W):
    joblib.dump(pipe, directory / (name + ".pipe"), compress=3)
    if isinstance(net, nn.Module):
        torch.save(net.state_dict(), directory / (name + ".pt"))
    else:
        joblib.dump(net, directory / (name + ".joblib"), compress=3)


def restore(name, c, dim, seed, directory=W):
    pipe = joblib.load(directory / (name + ".pipe"))
    if c["model"] == "MLP":
        net = network(dim, c, seed)
        net.load_state_dict(torch.load(directory / (name + ".pt"), weights_only=True))
    else:
        net = joblib.load(directory / (name + ".joblib"))
    return net, pipe
