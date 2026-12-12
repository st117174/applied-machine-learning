"""Small fully connected networks and a common loop for regression and classification."""

from time import perf_counter
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


def tensor(a):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32)


def fit(
    x,
    y,
    train,
    valid,
    seed=424,
    width=32,
    depth=2,
    act="ReLU",
    lr=0.001,
    batch=128,
    wd=0.0001,
    opt="Adam",
    epochs=90,
    patience=12,
    regression=False,
    dropout=0.0,
    exponent=1.0,
):
    start = perf_counter()
    torch.manual_seed(seed)
    layers = []
    n = x.shape[1]
    for _ in range(depth):
        layers.extend([nn.Linear(n, width), getattr(nn, act)()])
        if dropout:
            layers.append(nn.Dropout(dropout))
        n = width
    m = nn.Sequential(*layers, nn.Linear(n, 1), nn.Flatten(0))
    store = dict(
        seed=seed,
        width=width,
        depth=depth,
        act=act,
        lr=lr,
        batch=batch,
        wd=wd,
        opt=opt,
        parameters=sum(p.numel() for p in m.parameters()),
    )
    optimizer = getattr(torch.optim, opt)(
        m.parameters(),
        lr=lr,
        weight_decay=wd,
        **({"momentum": 0.9} if opt == "SGD" else {}),
    )
    a, b = tensor(x), tensor(y)
    loss = (
        nn.MSELoss()
        if regression
        else nn.BCEWithLogitsLoss(
            pos_weight=tensor(((1 - b[train].mean()) / b[train].mean()) ** exponent)
        )
    )
    best = np.inf
    history = []
    indices = torch.as_tensor(train)
    for epoch in range(1, epochs + 1):
        m.train()
        gradients = []
        for idx in indices[torch.randperm(len(indices))].split(batch):
            optimizer.zero_grad(set_to_none=True)
            value = loss(m(a[idx]), b[idx])
            value.backward()
            gradients.append(
                [p.grad.norm().item() for p in m.parameters() if p.ndim > 1]
            )
            optimizer.step()
        m.eval()
        with torch.no_grad():
            vt = loss(m(a[train]), b[train]).item()
            vv = loss(m(a[valid]), b[valid]).item()
            w = np.array([p.norm().item() for p in m.parameters() if p.ndim > 1])
            g = np.mean(gradients, axis=0)
            history.append(
                dict(
                    epoch=epoch,
                    train=vt,
                    valid=vv,
                    weight=np.linalg.norm(w),
                    gradient=np.linalg.norm(g),
                    **{f"w{i}": v for i, v in enumerate(w)},
                    **{f"g{i}": v for i, v in enumerate(g)},
                )
            )
        if vv < best - 1.0e-6:
            best = vv
            state = {k: v.clone() for k, v in m.state_dict().items()}
            chosen = epoch
        if epoch - chosen >= patience:
            break
    m.load_state_dict(state)
    with torch.no_grad():
        raw = m(a).numpy()
    p = raw if regression else torch.sigmoid(tensor(raw)).numpy()
    store.update(
        best=chosen,
        stop=epoch,
        seconds=perf_counter() - start,
        loss=best,
        ap=np.nan if regression else average_precision_score(y[valid], p[valid]),
    )
    return state, store, history, p


def controls():
    rng = np.random.default_rng(424)
    x = rng.uniform(-np.pi, np.pi, (1000, 1))
    y = np.sin(x.ravel())
    train, val, test = np.split(rng.permutation(len(x)), [700, 850])
    for name, target in [("sine", y)] + [
        ("shuffled", rng.permutation(y)) for _ in range(30)
    ]:
        _, run, _, p = fit(x, target, train, val, act="Tanh", lr=0.01, regression=True)
        yield dict(
            task=name,
            rmse=np.sqrt(np.mean((p[test] - target[test]) ** 2)),
            constant=np.sqrt(np.mean((target[train].mean() - target[test]) ** 2)),
            epochs=run["stop"],
        )
