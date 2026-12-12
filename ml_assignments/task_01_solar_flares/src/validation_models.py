"""Nonnegative linear count models for repeated, profile-grouped validation."""

import numpy as np
from scipy.optimize import minimize, nnls
from sklearn.preprocessing import OneHotEncoder

from data import FIELDS

RIDGE = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 1000)
PENALTIES = (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01)
EXTENSIONS = ("morphology", "partial_pooling", "poisson_identity")

# Unions of category indicators. Each set of codes refers to just one field.
GROUPS = {
    "CDEF": ("zurich", "CDEF"),
    "DEF": ("zurich", "DEF"),
    "EF": ("zurich", "EF"),
    "AK": ("largest", "AK"),
    "HK": ("largest", "HK"),
    "IC": ("distribution", "IC"),
    "compact": ("distribution", "C"),
    "steady": ("activity", "2"),
    "growth": ("evolution", "3"),
    "prior": ("previous", "23"),
    "large": ("area", "2"),
}


def physical(x):
    return {
        name: x[field].isin(list(codes)).to_numpy(float) for name, (field, codes) in GROUPS.items()
    }


def ridge_terms(x):
    p = physical(x)
    return np.column_stack(
        [p[key] for key in ("DEF", "EF", "AK", "HK", "IC", "prior")]
        + [
            p[i] * p[j]
            for i, j in (
                ("AK", "IC"),
                ("DEF", "IC"),
                ("DEF", "AK"),
                ("IC", "growth"),
                ("DEF", "prior"),
                ("HK", "IC"),
            )
        ]
    )


def positive(train, y, valid, penalties=RIDGE):
    """Fit the eight-field reference ridge with a nonnegative raw intercept."""
    fields = [key for key in FIELDS if key not in ("historical", "this_pass")]
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    a = np.column_stack([enc.fit_transform(train[fields]), ridge_terms(train)])
    b = np.column_stack([enc.transform(valid[fields]), ridge_terms(valid)])
    keep = np.ptp(a, axis=0) > 0
    a, b = a[:, keep], b[:, keep]
    mu, sd = a.mean(0), a.std(0)
    z = (a - mu) / sd
    design = np.column_stack([np.ones(len(y)), z + mu / sd])
    target = np.r_[y, np.zeros(len(sd))]
    out = []
    for lam in penalties:
        penalty = np.eye(design.shape[1])[1:] * np.sqrt(len(y) * lam)
        coeff = nnls(np.vstack([design, penalty]), target)[0]
        out.append(coeff[0] + b @ (coeff[1:] / sd))
    return np.column_stack(out)


def morphology(x):
    p = physical(x)
    pairs = [
        (i, j)
        for i in ("DEF", "EF")
        for j in ("AK", "HK", "IC", "compact", "steady", "growth", "prior", "large")
    ]
    pairs.extend(
        [
            ("AK", "IC"),
            ("HK", "IC"),
            ("IC", "growth"),
            ("IC", "prior"),
            ("AK", "prior"),
            ("growth", "prior"),
        ]
    )
    return np.column_stack(list(p.values())), np.column_stack([p[i] * p[j] for i, j in pairs])


def designs(train, valid):
    """Use training-only frequencies and scales for pooled and detailed terms."""
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    detail = enc.fit_transform(train[FIELDS])
    detail_val = enc.transform(valid[FIELDS])
    useful = (detail.sum(0) >= 2) & (detail.sum(0) <= len(train) - 2)
    a, b = morphology(train)
    c, d = morphology(valid)
    for pooled in [False, True]:
        k = np.column_stack([a, b, detail[:, useful]]) if pooled else np.column_stack([a, b])
        v = np.column_stack([c, d, detail_val[:, useful]]) if pooled else np.column_stack([c, d])
        sd = k.std(0)
        mult = np.ones(len(sd))
        if pooled:
            mult[a.shape[1] :] = 2.0
            mult[a.shape[1] + b.shape[1] :] = 3.0
            mult *= np.maximum(1.0, 0.25 / np.maximum(sd, 1e-8))
        ok = sd > 1e-10
        scale = sd[ok] * mult[ok]
        # Centering is absorbed by the intercept. Scale multipliers set the penalty.
        yield (
            np.column_stack([np.ones(len(train)), k[:, ok] / scale]),
            np.column_stack([np.ones(len(valid)), v[:, ok] / scale]),
        )


def poisson(a, z, lam, start):
    # Identity link, nonnegative coefficients. Poisson loss used as a scoring rule for the mean.
    def loss(beta):
        mu = np.einsum("ij,j->i", a, beta)
        assert np.isfinite(mu).all() and (mu > 0).all()
        r = (mu - z * np.log(mu)).mean() + 0.5 * lam * (beta[1:] @ beta[1:])
        grad = np.einsum("ij,i->j", a, 1 - z / mu) / len(z)
        grad[1:] += lam * beta[1:]
        return r, grad

    bounds = [(1e-7, None)] + [(0.0, None)] * (a.shape[1] - 1)
    r = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 600, "ftol": 1e-14, "gtol": 1e-7, "maxls": 60},
    )
    low = np.r_[1e-7, np.zeros(len(r.x) - 1)]
    w = r.x.copy()
    # Refine the bounded solution until the first-order conditions hold.
    for _ in range(50):
        val, grad = loss(w)
        if np.max(np.abs(np.minimum(w - low, grad))) < 2e-6:
            return w
        mu = a @ w
        H = (a.T * (z / mu**2)) @ a / len(z) + np.diag(np.r_[1e-10, np.full(len(w) - 1, lam)])
        L = np.linalg.cholesky(H)
        dest = low + nnls(L.T, np.linalg.solve(L, H @ (w - low) - grad), maxiter=5000)[0]
        for j in range(40):
            tmp = w + (dest - w) * (0.5**j)
            if loss(tmp)[0] <= val + 1e-4 * (grad @ (tmp - w)):
                w = tmp
                break
    raise ArithmeticError(np.max(np.abs(np.minimum(w - low, grad))))


def extensions(train, y, valid):
    """Predict all three loss/design combinations on a held-out block."""
    out = np.empty((len(valid), len(EXTENSIONS), len(PENALTIES)))
    for i, (a, v) in enumerate(designs(train, valid)):
        gram = a.T @ a / len(y)
        scores = a.T @ y / len(y)
        coef = np.r_[y.mean(), np.zeros(a.shape[1] - 1)]
        for k, r in enumerate(PENALTIES):
            L = np.linalg.cholesky(gram + np.diag(np.r_[0.0, np.full(len(scores) - 1, r)]))
            w = nnls(L.T, np.linalg.solve(L, scores), maxiter=5000)[0]
            out[:, i, k] = v @ w
            if i == 1:
                coef = poisson(a, y, r, coef)
                out[:, 2, k] = v @ coef
    assert np.isfinite(out).all() and (out >= 0).all()
    return out
