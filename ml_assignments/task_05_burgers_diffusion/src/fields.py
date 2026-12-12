"""Periodic viscous Burgers fields via the Cole-Hopf map."""

import numpy as np
from scipy.interpolate import griddata
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"
N = 64
T = 16
NU = 0.1
DX = 2 * np.pi / N
DT = 0.1
SEED = 520


def solve(seed, n=N):
    rng = np.random.default_rng(seed)
    amplitudes = rng.uniform(-0.5, 0.5, 5)
    freq = rng.integers(1, 5, 5)
    phase = rng.uniform(0, 2 * np.pi, 5)

    def wave(x):
        return np.sin(x[:, None] * freq + phase) @ amplitudes

    u0 = wave(DX * np.arange(N))
    field = wave(2 * np.pi * np.arange(n) / n)
    phi = np.exp(4 * (field - u0.min()) / np.ptp(u0) - 2)
    k = np.fft.fftfreq(n, 1 / n)
    times = DT * np.arange(T)[:, None]
    c = np.fft.fft(phi) * np.exp(-NU * times * k**2)
    den = np.fft.ifft(c).real
    assert den.min() > 0
    return -2 * NU * np.fft.ifft(1j * k * c).real / den


def masks(n, seed):
    rng = np.random.default_rng(seed)
    order = rng.random((n, T * N)).argsort(1)
    return np.stack([(order < k).reshape(n, T, N) for k in (51, 102)])


def create():
    fields = np.array([solve(SEED + i) for i in range(200)])
    mask = masks(200, 1901)
    fine = np.array([solve(SEED + i, 2 * N)[:, ::2] for i in range(200)])
    np.savez_compressed(
        OUT / "fields.npz",
        u=fields,
        masks=mask,
        fine_error=np.sqrt(np.mean((fine - fields) ** 2, axis=(1, 2))),
        seed=SEED + np.arange(200),
        part=np.repeat(["train", "valid", "test"], [140, 30, 30]),
    )
    return fields, mask


def residual(u):
    v = u[..., 1:-1, :]
    right, left = np.roll(v, -1, -1), np.roll(v, 1, -1)
    return (
        (u[..., 2:, :] - u[..., :-2, :]) / (2 * DT)
        + (right**2 - left**2) / (4 * DX)
        - NU * (right + left - 2 * v) / DX**2
    )


def interpolate(u, mask):
    ti, xi = np.indices((T, N))
    grid = np.stack([ti * DT, xi * DX], axis=-1)
    points = np.concatenate([grid[mask] + [0, s] for s in (-2 * np.pi, 0, 2 * np.pi)])
    value = np.tile(u[mask], 3)
    y = griddata(points, value, grid, method="linear")
    y[np.isnan(y)] = griddata(points, value, grid[np.isnan(y)], method="nearest")
    return y


def rms(x):
    return np.sqrt(np.mean(x * x))
