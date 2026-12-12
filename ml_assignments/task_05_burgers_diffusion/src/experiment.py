"""Train three networks from random weights and compare paired reconstructions."""

import time, resource, sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fields import OUT, create, masks, interpolate, residual, rms

STEPS = 20
s = torch.arange(STEPS + 1) / STEPS
schedule = torch.cos((s + 0.008) / 1.008 * torch.pi / 2) ** 2
alpha = (schedule[1:] / schedule[:-1]).clamp(0.001, 0.9999)
abar = torch.cumprod(alpha, dim=0)


class Convolution(nn.Conv2d):
    def forward(self, x):
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        return super().forward(F.pad(x, (0, 0, 1, 1), mode="replicate"))


def model():
    modules = []
    for i in range(5):
        modules.append(Convolution(4 if i == 0 else 16, 1 if i == 4 else 16, 3))
        if i < 4:
            modules.append(nn.SiLU())
    return nn.Sequential(*modules)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32).reshape(-1, 1, 16, 64)


def inputs(name, x, m, g):
    obs = x * m
    if name == "cnn":
        return torch.cat([obs, m, 0 * m, 0 * m], 1)
    t = torch.randint(0, STEPS, (len(x), 1, 1, 1), generator=g)
    a = abar[t]
    z = a.sqrt() * x + (1 - a).sqrt() * torch.randn(x.shape, generator=g)
    return torch.cat([obs, m if name == "ddpm" else m * 0, z, (t + 1) / STEPS + 0 * m], 1)


@torch.no_grad()
def sample(net, name, obs, m, seed):
    if name == "cnn":
        return net(torch.cat([obs, m, 0 * m, 0 * m], 1))
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(m.shape, generator=g)
    for i in reversed(range(STEPS)):
        x = net(torch.cat([obs, m if name == "ddpm" else m * 0, z, (i + 1) / STEPS + 0 * m], 1))
        if not i:
            return x
        a, b, c = alpha[i], abar[i], abar[i - 1]
        z = (c.sqrt() * (1 - a) * x + a.sqrt() * (1 - c) * z) / (1 - b)
        z = z + ((1 - c) * (1 - a) / (1 - b)).sqrt() * torch.randn(m.shape, generator=g)


def fit(name, u, mask, trial=False):
    start, cpu = time.perf_counter(), time.process_time()
    torch.manual_seed(522)
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    nt, nv, limit = (14, 3, 2) if trial else (140, 30, 30)
    scale = rms(u[:nt])
    train = tensor(np.tile(u[:nt] / scale, (2, 1, 1)))
    val = tensor(np.tile(u[140 : 140 + nv] / scale, (2, 1, 1)))
    mv = tensor(mask[:, 140 : 140 + nv])
    xv = inputs(name, val, mv, torch.Generator().manual_seed(523))
    best = np.inf
    log = []
    for epoch in range(1, limit + 1):
        xt = inputs(
            name,
            train,
            tensor(masks(nt, 2000 + epoch)),
            torch.Generator().manual_seed(3000 + epoch),
        )
        net.train()
        order = torch.randperm(len(xt), generator=torch.Generator().manual_seed(4000 + epoch))
        losses = []
        for idx in order.split(20):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(xt[idx]), train[idx])
            loss.backward()
            opt.step()
            losses.extend([loss.item()] * len(idx))
        net.eval()
        with torch.no_grad():
            err = F.mse_loss(net(xv), val).item()
        log.append(dict(model=name, trial=trial, epoch=epoch, train=np.mean(losses), valid=err))
        if err < best:
            best = err
            chosen = epoch
            weights = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch - chosen >= 6:
            break
    seconds, used = time.perf_counter() - start, time.process_time() - cpu
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )
    assert np.isfinite(best)
    if not trial:
        torch.save(weights, OUT / "weights" / f"{name}.pt")
    info = dict(
        model=name,
        trial=trial,
        parameters=sum(p.numel() for p in net.parameters()),
        best=chosen,
        stop=epoch,
        seconds=seconds,
        cpu=used,
        peak_mib=memory,
        scale=scale,
        loss=best,
        steps=epoch * ((len(train) + 19) // 20),
    )
    print(info, flush=True)
    net.load_state_dict(weights)
    return net, info, log


def evaluate(u, m, networks, scale):
    y = u[170:]
    results = {}
    for p, density in enumerate((5, 10)):
        mask = m[p, 170:]
        mt = tensor(mask)
        obs = tensor(y / scale) * mt
        results[f"linear{density}"] = np.array([[interpolate(a, b) for a, b in zip(y, mask)]])
        for name, net in networks.items():
            results[name + str(density)] = np.stack(
                [
                    sample(net, name, obs, mt, 5000 + j).numpy()[:, 0] * scale
                    for j in range(1 if name == "cnn" else 3)
                ]
            )
    np.savez_compressed(OUT / "predictions.npz", **results)
    return results


def measure(y, m, results, baseline="linear"):
    for p, density in enumerate((5, 10)):
        for name in [baseline, "cnn", "ddpm", "blind", "truth"]:
            predictions = results[name + str(density)] if name != "truth" else y[None]
            for i, (a, mask) in enumerate(zip(y, m[p])):
                series = predictions[:, i]
                for j, b in enumerate([*series, series.mean(0)]):
                    yield dict(
                        density=density,
                        model=name,
                        case=i + 170,
                        draw=j if j < len(series) else -1,
                        rmse=rms(a - b),
                        hidden=rms((a - b)[~mask]),
                        sensor=rms((a - b)[mask]),
                        pde=rms(residual(b)),
                        spread=rms(series.std(axis=0)),
                        slope=np.max(abs(np.roll(a, -1, 1) - a)) / (2 * np.pi / 64),
                    )


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    (OUT / "weights").mkdir(exist_ok=True)
    u, m = create()
    runs, history, networks = [], [], {}
    for trial in [True, False]:
        for name in ["ddpm", "blind", "cnn"]:
            net, run, log = fit(name, u, m, trial)
            runs.append(run)
            history.extend(log)
            networks[name] = net
            pd.DataFrame(runs).to_csv(OUT / "runs.csv", index=False)
            pd.DataFrame(history).to_csv(OUT / "history.csv", index=False)
            if sum(r["cpu"] for r in runs) > 7200:
                raise TimeoutError("CPU budget exceeded")
    predictions = evaluate(u, m, networks, run["scale"])
    pd.DataFrame(measure(u[170:], m[:, 170:], predictions)).to_csv(OUT / "errors.csv", index=False)


if __name__ == "__main__":
    main()
