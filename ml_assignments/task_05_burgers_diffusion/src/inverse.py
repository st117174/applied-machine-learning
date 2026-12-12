"""One damped Gauss-Newton correction of a periodic heat fit from sensors."""

import numpy as np
from fields import N, T, DX, DT, NU

X = DX * np.arange(N)[:, None]
K = np.arange(1, 5)[None, :]
BASIS = np.column_stack([np.cos(X * K), np.sin(X * K)])
LOG_BASIS = np.column_stack([-np.sin(X * K) / K, np.cos(X * K) / K]) / (2 * NU)
DECAY = np.exp(-NU * DT * np.arange(T)[:, None] * np.fft.fftfreq(N, 1 / N) ** 2)
HEAT = (
    BASIS[None] * np.exp(-NU * DT * np.arange(T)[:, None, None] * np.tile(K, 2) ** 2)
).reshape(-1, 8)


def solve_system(matrix, values):
    return np.linalg.solve(matrix.T @ matrix + 0.1 * np.eye(8), matrix.T @ values)


def propagate(coef, grad=False):
    phi = np.exp(LOG_BASIS @ coef)
    init = (
        phi[:, None] * np.column_stack([np.ones(N), LOG_BASIS])
        if grad
        else phi[:, None]
    )
    modes = np.fft.fft(init, axis=0)[None] * DECAY[:, :, None]
    a = np.fft.ifft(modes, axis=1).real
    b = (
        -2
        * NU
        * np.fft.ifft(1j * np.fft.fftfreq(N, 1 / N)[None, :, None] * modes, axis=1).real
    )
    assert a[:, :, 0].min() > 0
    u = b[:, :, 0] / a[:, :, 0]
    if not grad:
        return u
    return u, (b[:, :, 1:] - u[:, :, None] * a[:, :, 1:]) / a[:, :, 0, None]


def estimate(values, mask):
    c = solve_system(HEAT[mask.ravel()], values)
    u, J = propagate(c, True)
    c += solve_system(J[mask], values - u[mask])
    return propagate(c)


def prior(sparse, m):
    return np.array([estimate(a[b], b) for a, b in zip(sparse, m)])
