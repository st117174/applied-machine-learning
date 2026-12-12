"""Select the nonnegative forecast on 1978 training profiles only."""

import platform
import time
import warnings
from dataclasses import asdict
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold

from count_model import CFG, PositiveMean, design_matrix, grid, pipeline
from data import FIELDS, OUT, ROOT, partitions, read_data, save_json
from extension import search as prior_search


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def blocks(index, groups):
    for rep, seed in enumerate(CFG["cv_seeds"]):
        cv = GroupKFold(CFG["blocks"], shuffle=seed is not None, random_state=seed)
        for k, (a, b) in enumerate(cv.split(index, groups=groups[index])):
            yield rep, k, index[a], index[b]


def tune(X, y, groups, index, outer, ledger):
    """Reuse the feature transformation only within an identical training fold."""
    settings = grid()
    guesses = np.full((len(settings), len(CFG["cv_seeds"]), len(y)), np.nan)
    residual = np.zeros(len(settings))
    for rep, k, a, b in blocks(index, groups):
        if not np.isfinite(y[a]).all():
            raise ValueError("Held-out observations reached a training fold")
        for group in np.unique(groups[b]):
            ledger.append((outer, rep, k, group))
        for basis in CFG["bases"]:
            trans = design_matrix(basis)
            A = trans.fit_transform(X.iloc[a])
            B = trans.transform(X.iloc[b])
            for i, s in enumerate(settings):
                if s.basis != basis:
                    continue
                model = PositiveMean(s.loss, s.penalty).fit(A, y[a])
                residual[i] = max(residual[i], model.optimality_)
                guesses[i, rep, b] = model.predict(B)
    delta = guesses[:, :, index] - y[index]
    assert np.isfinite(delta).all()
    score = np.sqrt((delta**2).mean(axis=(1, 2)))
    best = int(score.argmin())
    records = []
    for i, s in enumerate(settings):
        rec = dict(
            outer=outer,
            key=s.key,
            **asdict(s),
            rmse=score[i],
            mae=np.mean(np.abs(delta[i])),
            projected_gradient=residual[i],
        )
        rec.update(
            {
                f"rmse_{r}": float(np.sqrt(np.mean(err**2)))
                for r, err in enumerate(delta[i])
            }
        )
        records.append(rec)
    return settings[best], records, guesses[best]


def coefficient_table(model, X, y, index, groups):
    """Resample profiles with their multiplicities. Allow levels to drop out."""
    names = model["features"].get_feature_names_out()
    Z = model["features"].transform(X.iloc[index])
    reg = model["rate"]
    table = pd.DataFrame(
        dict(
            feature=names,
            support=Z.sum(axis=0).astype(int),
            standard=reg.coef_,
            beta=reg.raw_slopes_,
        )
    )
    table.to_csv(OUT / "count_coefficients.csv", index=False)
    top = np.argsort(-reg.coef_, kind="stable")[:3]
    rng = np.random.default_rng(CFG["seed"])
    members = [index[groups[index] == p] for p in np.unique(groups[index])]
    slopes = []
    for k in range(CFG["coefficient_bootstrap"]):
        rows = np.concatenate(
            [members[i] for i in rng.integers(len(members), size=len(members))]
        )
        trial = clone(model).fit(X.iloc[rows], y[rows])
        betas = dict(
            zip(trial["features"].get_feature_names_out(), trial["rate"].raw_slopes_)
        )
        for j in top:
            slopes.append((k, names[j], betas.get(names[j], np.nan)))
    boot = pd.DataFrame(slopes, columns=["draw", "feature", "beta"])
    boot.to_csv(OUT / "count_bootstrap.csv", index=False)
    correlation = np.corrcoef(Z.T)
    sensitivity = []
    for j in top:
        peer = np.argmax(
            np.where(np.arange(len(names)) == j, -1, np.abs(correlation[j]))
        )
        keep = np.arange(len(names)) != peer
        reduced = PositiveMean(reg.loss, reg.penalty).fit(Z[:, keep], y[index])
        v = boot[boot.feature == names[j]].beta.dropna()
        sensitivity.append(
            dict(
                feature=names[j],
                beta=reg.raw_slopes_[j],
                standard=reg.coef_[j],
                low=v.quantile(0.025),
                high=v.quantile(0.975),
                positive=(v > 1e-8).mean(),
                valid=len(v),
                peer=names[peer],
                correlation=correlation[j, peer],
                without_peer=reduced.raw_slopes_[
                    np.where(names[keep] == names[j])[0][0]
                ],
            )
        )
    pd.DataFrame(sensitivity).to_csv(OUT / "count_stability.csv", index=False)


def run():
    warnings.simplefilter("error", ConvergenceWarning)
    OUT.mkdir(exist_ok=True)
    data = read_data()
    groups, train, _, _ = partitions(data)
    X = data[FIELDS]
    y = np.full(len(data), np.nan)
    y[train] = data.C.iloc[train]
    ledger, scores, paired, choices = [], [], [], []
    start = time.perf_counter()
    for outer, (rep, k, a, b) in enumerate(blocks(train, groups)):
        setting, search, _ = tune(X, y, groups, a, outer, ledger)
        scores.extend(search)
        new = pipeline(setting).fit(X.iloc[a], y[a])
        former, _, old = prior_search(X, y, groups, a, outer)
        paired.append(
            pd.DataFrame(
                dict(
                    row=b + 1,
                    repeat=rep,
                    fold=k,
                    outer=outer,
                    y=y[b],
                    mean=y[a].mean(),
                    previous=former.predict(X.iloc[b]),
                    count=new.predict(X.iloc[b]),
                )
            )
        )
        choices.append(
            dict(
                outer=outer,
                repeat=rep,
                fold=k,
                n_train=len(a),
                n_valid=len(b),
                selected=setting.key,
                prior_basis=old["basis"],
                prior_alpha=old["alpha"],
                prior_ratio=old["rho"],
            )
        )
        print(
            f"Outer {outer + 1:02d}: {setting.key}, {len(b)} validation rows",
            flush=True,
        )
    pd.concat(paired).to_csv(OUT / "count_outer.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "count_choices.csv", index=False)
    setting, search, cv = tune(X, y, groups, train, -1, ledger)
    scores.extend(search)
    pd.DataFrame(ledger, columns=["outer", "repeat", "fold", "profile"]).to_csv(
        OUT / "count_folds.csv", index=False
    )
    pd.DataFrame(scores).to_csv(OUT / "count_search.csv", index=False)
    pd.DataFrame(
        dict(row=train + 1, **{f"cv_{j}": arr[train] for j, arr in enumerate(cv)})
    ).to_csv(OUT / "count_cv.csv", index=False)
    fit = pipeline(setting).fit(X.iloc[train], y[train])
    joblib.dump(fit, OUT / "count.joblib", compress=3)
    coefficient_table(fit, X, y, train, groups)
    selection = dict(
        selected=setting.key,
        **asdict(setting),
        train_mean=float(y[train].mean()),
        raw_intercept=fit["rate"].raw_intercept_,
        standard_intercept=fit["rate"].intercept_,
        optimality=fit["rate"].optimality_,
        procedures=len(choices),
        candidates=len(grid()),
        elapsed_seconds=time.perf_counter() - start,
        system=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        protocol_sha256=file_hash(ROOT / "PROTOCOL.md"),
        config_sha256=file_hash(ROOT / "config/counts.json"),
        model_sha256=file_hash(OUT / "count.joblib"),
    )
    save_json(OUT / "count_selection.json", selection)
    print("Selected", setting.key, "in", round(selection["elapsed_seconds"], 2), "s")


if __name__ == "__main__":
    run()
