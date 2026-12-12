"""Learn the residual of a sensor-only physical estimate from random weights."""

import resource
import sys
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import torch
from experiment import STEPS, Convolution, abar, alpha, measure, tensor
from fields import OUT, masks
from inverse import prior
from torch import nn
from torch.nn import functional as F

UNIT = 0.01
NAMES = ["ddpm", "cnn", "blind"]


def model():
    modules = []
    for j in range(5):
        modules.append(Convolution(6 if j == 0 else 16, 1 if j == 4 else 16, 3))
        if j < 4:
            modules.append(nn.SiLU())
    return nn.Sequential(*modules)


def prepare(y, m):
    r = prior(y * m, m)
    return tensor(y * m), tensor(m), tensor(r), tensor((y - r) / UNIT)


def channels(name, obs, m, r, z, t):
    return torch.cat(
        [obs, m if name != "blind" else 0 * m, r, (obs - r * m) / UNIT, z, t + 0 * m], 1
    )


def batch(name, data, seed):
    obs, m, r, target = data
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(0, STEPS, (len(m), 1, 1, 1), generator=g)
    a = abar[t]
    z = a.sqrt() * target + (1 - a).sqrt() * torch.randn(m.shape, generator=g)
    if name == "cnn":
        z, t = 0 * m, -1
    return channels(name, obs, m, r, z, (t + 1) / STEPS), target


@torch.no_grad()
def sample(net, name, obs, m, r, seed):
    if name == "cnn":
        return r + UNIT * net(channels(name, obs, m, r, 0 * m, 0))
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(m.shape, generator=g)
    for i in reversed(range(STEPS)):
        x = net(channels(name, obs, m, r, z, (i + 1) / STEPS))
        if not i:
            return r + UNIT * x
        a, b, c = alpha[i], abar[i], abar[i - 1]
        z = (c.sqrt() * (1 - a) * x + a.sqrt() * (1 - c) * z) / (1 - b)
        z += ((1 - c) * (1 - a) / (1 - b)).sqrt() * torch.randn(m.shape, generator=g)


def fit(name, u, m, trial):
    wall, cpu = perf_counter(), process_time()
    nt, nv, limit = (14, 3, 2) if trial else (140, 30, 30)
    torch.manual_seed(522)
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    y = np.tile(u[:nt], (2, 1, 1))
    v = np.tile(u[140 : 140 + nv], (2, 1, 1))
    xv, yv = batch(name, prepare(v, m[:, 140 : 140 + nv].reshape(-1, 16, 64)), 523)
    best = np.inf
    records = []
    for epoch in range(1, limit + 1):
        mask = masks(nt, 2000 + epoch).reshape(-1, 16, 64)
        xx, yy = batch(name, prepare(y, mask), 3000 + epoch)
        order = torch.randperm(len(y), generator=torch.Generator().manual_seed(4000 + epoch))
        net.train()
        train = []
        for ids in order.split(20):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(xx[ids]), yy[ids])
            loss.backward()
            opt.step()
            train.extend([loss.item()] * len(ids))
        net.eval()
        with torch.no_grad():
            err = F.mse_loss(net(xv), yv).item()
        records.append(dict(model=name, trial=trial, epoch=epoch, train=np.mean(train), valid=err))
        if err < best:
            chosen, best = epoch, err
            weights = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch - chosen >= 6:
            break
    net.load_state_dict(weights)
    if not trial:
        torch.save(weights, OUT / "weights" / f"correction_{name}.pt")
    info = dict(
        model=name,
        trial=trial,
        parameters=sum(p.numel() for p in net.parameters()),
        best=chosen,
        stop=epoch,
        loss=best,
        steps=epoch * ((len(y) + 19) // 20),
        seconds=perf_counter() - wall,
        cpu=process_time() - cpu,
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
    )
    print(info, flush=True)
    return net, info, records


def predict(nets, observations, masks):
    result = {}
    for pct, sparse, m in zip([5, 10], observations, masks):
        field = prior(sparse, m)
        result[f"physical{pct}"] = field[None]
        for name, net in nets.items():
            result[name + str(pct)] = np.stack(
                [
                    sample(
                        net.eval(), name, tensor(sparse), tensor(m), tensor(field), 5000 + j
                    ).numpy()[:, 0]
                    for j in range(1 if name == "cnn" else 3)
                ]
            )
    return result


def scores(u, m, fields):
    return pd.DataFrame(measure(u, m, fields, baseline="physical"))


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = np.load(OUT / "fields.npz")
    u, m = d["u"], d["masks"]
    nets, runs, records = {}, [], []
    for trial in [True, False]:
        for name in NAMES:
            net, r, h = fit(name, u, m, trial)
            nets[name] = net
            runs.append(r)
            records.extend(h)
            pd.DataFrame(runs).to_csv(OUT / "correction_runs.csv", index=False)
            pd.DataFrame(records).to_csv(OUT / "correction_history.csv", index=False)
            if sum(a["cpu"] for a in runs) > 3600:
                raise TimeoutError("Correction CPU budget")
    fields = predict(nets, u[None, 170:] * m[:, 170:], m[:, 170:])
    np.savez_compressed(OUT / "correction_fields.npz", **fields)
    scores(u[170:], m[:, 170:], fields).to_csv(OUT / "correction_errors.csv", index=False)


if __name__ == "__main__":
    run()
