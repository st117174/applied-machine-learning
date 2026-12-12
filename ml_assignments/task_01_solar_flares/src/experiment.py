"""Grouped model selection and scientific diagnostics for UCI Solar Flare."""
from dataclasses import asdict
import platform
import warnings

from sklearn.base import clone
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from data import C, FIELDS, OUT, folds, partitions, read_data, save_json
from models import candidates, design, estimator, fit_pipeline, forward, inverse

warnings.simplefilter("error", ConvergenceWarning)


def metrics(y, pred):
    return dict(mae=mean_absolute_error(y, pred), rmse=np.sqrt(mean_squared_error(y, pred)),
                r2=r2_score(y, pred), negative=np.mean(pred < 0), bias=np.mean(pred-y))


def cross_validate(X, y, splits, specs):
    # Reuse the same fold-fitted design across estimators that share a basis.
    predictions = {s: np.full(len(y), np.nan) for s in specs}
    for train, valid in splits:
        for basis in dict.fromkeys(s.basis for s in specs):
            builder = design(basis)
            A = builder.fit_transform(X.iloc[train])
            B = builder.transform(X.iloc[valid])
            for s in (s for s in specs if s.basis == basis):
                fit = estimator(s).fit(A, forward(y[train], s.target))
                predictions[s][valid] = inverse(fit.predict(B), s.target)
    return predictions


def choose(specs, oof, index, y):
    return min(specs, key=lambda s: mean_squared_error(y[index], oof[s][index]))


def hypothesis_table(X, y, idx, groups):
    rng = np.random.default_rng(C["seed"])
    labels = groups[idx]
    unique, gids = np.unique(labels, return_inverse=True)
    records = []
    for name, flag in [("morphology", X.zurich.isin(list("DEF"))), ("prior_activity", X.previous != "1")]:
        flag = flag.to_numpy()[idx]
        def contrast(rows):
            active = flag[rows]
            if active.all() or not active.any():
                return np.nan
            return y[idx[rows[active]]].mean() - y[idx[rows[~active]]].mean()
        members = [np.flatnonzero(gids == j) for j in range(len(unique))]
        draws = [contrast(np.concatenate([members[j] for j in rng.integers(len(unique), size=len(unique))]))
                 for _ in range(C["hypothesis_bootstrap"])]
        low, high = np.nanquantile(draws, [.025, .975])
        records.append(dict(hypothesis=name, n1=flag.sum(), n0=(~flag).sum(),
                            mean1=y[idx[flag]].mean(), mean0=y[idx[~flag]].mean(),
                            difference=contrast(np.arange(len(idx))), low=low, high=high,
                            valid_draws=np.isfinite(draws).sum()))
    pd.DataFrame(records).to_csv(OUT / "hypotheses.csv", index=False)


def stability(X, y, train, groups, spec, *, fitted=None, prefix=""):
    base = fit_pipeline(X.iloc[train], y[train], spec) if fitted is None else fitted
    builder = base["basis"]
    names = builder.get_feature_names_out()
    Z = builder.transform(X.iloc[train])
    coef = base["reg"].coef_
    raw = coef / builder["scale"].scale_
    strongest = np.argsort(-np.abs(coef), kind="stable")[:3]
    rng = np.random.default_rng(C["seed"] + 1)
    members = [train[groups[train] == g] for g in np.unique(groups[train])]
    draws = []
    for iteration in range(C["bootstrap"]):
        sample = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        fit = clone(base).fit(X.iloc[sample], y[sample])
        encoder = fit["basis"]
        weights = dict(zip(encoder.get_feature_names_out(), fit["reg"].coef_ / encoder["scale"].scale_))
        for j in strongest:
            draws.append(dict(draw=iteration, feature=names[j], beta=weights.get(names[j], np.nan)))
    boot = pd.DataFrame(draws)
    boot.to_csv(OUT / (prefix + "bootstrap.csv"), index=False)
    results = []
    corr = np.corrcoef(Z.T)
    for j in strongest:
        others = abs(corr[j]).copy()
        others[j] = -1
        peer = np.argmax(others)
        keep = np.arange(len(names)) != peer
        reduced = clone(base["reg"]).fit(Z[:, keep], y[train])
        revised = reduced.coef_[np.flatnonzero(np.flatnonzero(keep) == j)[0]] / builder["scale"].scale_[j]
        v = boot.loc[boot.feature == names[j], "beta"].dropna()
        results.append(dict(feature=names[j], beta=raw[j], standard_beta=coef[j], low=v.quantile(.025),
                            high=v.quantile(.975), positive=(v > 0).mean(), valid=len(v), peer=names[peer],
                            correlation=corr[j,peer], without_peer=revised))
    pd.DataFrame(results).to_csv(OUT / (prefix + "stability.csv"), index=False)


def run():
    OUT.mkdir(exist_ok=True)
    data = read_data()
    X, y = data[FIELDS], data.C.to_numpy(dtype=float)
    groups, train, test, transfer = partitions(data)
    blocks = folds(train, groups)
    partition = np.full(len(y), "train", dtype=object)
    partition[test], partition[transfer] = "test", "transfer"
    fold_id = np.full(len(y), -1)
    for i, (_, valid) in enumerate(blocks):
        fold_id[valid] = i
    pd.DataFrame(dict(row=np.arange(1,len(y)+1), profile=groups, split=partition, fold=fold_id)).to_csv(OUT/"splits.csv",index=False)
    save_json(OUT/"data_audit.json", dict(rows=len(y), distinct_profiles=len(set(groups)),
        exact_duplicate_excess=int(data.duplicated().sum()), distinct_full_rows=len(data.drop_duplicates()),
        missing=int(data.isna().sum().sum()), conflicting_profiles=int(data.groupby(FIELDS).C.nunique().gt(1).sum()),
        categories={k:dict(X[k].value_counts().astype(int).items()) for k in FIELDS},
        sample={s:{"rows":int(len(idx)), "profiles":len(set(groups[idx]))} for s,idx in
                [("train",train),("test",test),("transfer",transfer)]}))
    specs = candidates()
    raw = [s for s in specs if s.target == "raw"]
    oof = cross_validate(X, y, blocks, specs)
    search = []
    for s in specs:
        scores = [metrics(y[b],oof[s][b])["rmse"] for _,b in blocks]
        search.append(dict(key=s.key, **asdict(s), **metrics(y[train],oof[s][train]),
                           fold_sd=np.std(scores,ddof=1), **{f"fold_{k}":v for k,v in enumerate(scores)}))
    pd.DataFrame(search).to_csv(OUT/"search.csv",index=False)
    winner = choose(raw, oof, train, y)
    finalists = {label:choose([s for s in raw if s.label==label],oof,train,y)
                 for label in dict.fromkeys(s.label for s in raw)}
    for t in ("raw","sqrt","log"):
        finalists["scale_"+t] = choose([s for s in specs if s.family=="ridge" and s.basis=="add" and s.target==t],oof,train,y)
    nested = np.full(len(y),np.nan)
    records = []
    nested_splits = []
    for block,(a,b) in enumerate(blocks):
        inner_blocks = folds(a,groups)
        for k,(_,v) in enumerate(inner_blocks):
            nested_splits.extend(dict(outer=block,inner=k,row=int(row+1)) for row in v)
        inner = cross_validate(X,y,inner_blocks,raw)
        chosen = choose(raw,inner,a,y)
        nested[b] = fit_pipeline(X.iloc[a],y[a],chosen).predict(X.iloc[b])
        records.append(dict(fold=block, key=chosen.key))
    pd.DataFrame(nested_splits).to_csv(OUT/"nested_splits.csv",index=False)
    save_json(OUT/"selection.json", dict(winner=winner.key,finalists={k:v.key for k,v in finalists.items()},
                                         nested=records,nested_metrics=metrics(y[train],nested[train])))
    hypothesis_table(X,y,train,groups)
    stability_spec = winner if winner.family!="mean" else choose([s for s in raw if s.family!="mean"],oof,train,y)
    stability(X,y,train,groups,stability_spec)
    # All choices have been frozen. Evaluate the held-out outcomes once for each fixed candidate.
    rows, predictions = [], []
    for label,s in finalists.items():
        fit = fit_pipeline(X.iloc[train],y[train],s)
        if label == winner.label:
            joblib.dump(fit, OUT/"model.joblib", compress=3)
            basis = fit["basis"]
            slopes = fit["reg"].coef_ / basis["scale"].scale_
            intercept = fit["reg"].intercept_ - basis["scale"].mean_ @ slopes
            pd.DataFrame({"term":["intercept", *basis.get_feature_names_out()],
                          "coefficient":[intercept, *slopes]}).to_csv(OUT/"coefficients.csv",index=False)
        for name,idx in [("train",train),("cv",train),("test",test),("transfer",transfer)]:
            p = oof[s][idx] if name=="cv" else inverse(fit.predict(X.iloc[idx]),s.target)
            rows.append(dict(model=label,key=s.key,split=name,n=len(idx),**metrics(y[idx],p)))
            predictions.extend(dict(model=label,split=name,row=int(j+1),y=y[j],prediction=v)
                               for j,v in zip(idx,p))
    frame = pd.DataFrame(predictions)
    frame.to_csv(OUT/"predictions.csv",index=False)
    scales = frame[(frame.split=="cv") & frame.model.str.startswith("scale_")]
    comparison = scales.pivot(index=["row","y"],columns="model",values="prediction").reset_index()
    comparison["bin"] = pd.qcut(comparison["scale_raw"],5,labels=False,duplicates="drop")
    dispersion = []
    for scale in ("raw","sqrt","log"):
        for bucket, sample in comparison.groupby("bin"):
            error = sample.y - sample["scale_"+scale]
            dispersion.append(dict(scale=scale, bin=int(bucket)+1, n=len(sample),
                                   mean_y=sample.y.mean(), variance_y=sample.y.var(),
                                   mean_residual=error.mean(), variance_residual=error.var()))
    pd.DataFrame(dispersion).to_csv(OUT/"scale_bins.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"metrics.csv",index=False)
    pd.DataFrame({"row":train+1,"observed":y[train],"prediction":nested[train]}).to_csv(OUT/"nested_predictions.csv",index=False)
    selected = frame[(frame.model==winner.label)&(frame.split=="cv")].copy()
    selected["residual"] = selected.y-selected.prediction
    selected["bin"] = pd.qcut(selected.prediction,5,duplicates="drop")
    bins = selected.groupby("bin",observed=True).agg(n=("y","size"), mean_y=("y","mean"), var_y=("y","var"),
                          mean_prediction=("prediction","mean"), mean_residual=("residual","mean"),var_residual=("residual","var"))
    bins.reset_index().to_csv(OUT/"bins.csv",index=False)
    selected["zurich"] = X.iloc[selected.row.to_numpy()-1].zurich.to_numpy()
    selected.groupby("zurich").agg(n=("y","size"),mean_y=("y","mean"), mean_residual=("residual","mean"),
                                  sd_residual=("residual","std")).to_csv(OUT/"diagnostics.csv")
    save_json(OUT/"run.json",dict(python=platform.python_version(),sklearn=sklearn.__version__,
              seed=C["seed"],rows=len(y),candidate_count=len(specs),bootstrap_spec=stability_spec.key,
              y_counts={str(int(k)):int(v) for k,v in data.C.value_counts().sort_index().items()},
              split_counts={name:{str(int(k)):int(v) for k,v in data.C.iloc[idx].value_counts().sort_index().items()}
                            for name,idx in [("train",train),("test",test),("transfer",transfer)]}))
    print(f"Selected {winner.key}. Evaluated {len(specs)} candidates; completed both holdouts.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
