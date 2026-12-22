"""Test problems with known solutions. Each returns (A, x_true, b_exact)."""

import numpy as np


def _grid(n):
    if int(n) != n or n < 2:
        raise ValueError("n must be an integer >= 2")
    return (np.arange(n) + 0.5) / n


def differentiation(n=100):
    """Recover x from its integral over [0, t] (Volterra, mildly ill-posed)."""
    t = _grid(n)
    A = (np.tril(np.ones((n, n)), -1) + 0.5 * np.eye(n)) / n
    x = np.sin(np.pi * t)
    return A, x, A @ x


def backward_heat(n=100, time=0.01):
    """Recover the initial temperature of a rod from its later temperature.

    Heat equation u_t = u_xx on (0, 1), zero boundary values (severely ill-posed).
    """
    if not time > 0:
        raise ValueError("time must be positive")
    t = _grid(n)
    modes = np.arange(1, n + 1)
    S = np.sin(np.pi * np.outer(t, modes))
    A = 2 / n * (S * np.exp(-((np.pi * modes) ** 2) * time)) @ S.T
    x = t * (1 - t) * 4
    return A, x, A @ x


def deblurring(n=100, width=0.03):
    """Recover a 1-D signal blurred by a Gaussian kernel (severely ill-posed)."""
    if not width > 0:
        raise ValueError("width must be positive")
    t = _grid(n)
    A = np.exp(-((t[:, None] - t) ** 2) / (2 * width**2))
    A /= n * width * np.sqrt(2 * np.pi)
    x = np.exp(-((t - 0.3) ** 2) / 0.005) + 0.6 * np.exp(-((t - 0.7) ** 2) / 0.01)
    return A, x, A @ x


def add_noise(b, level, seed=None):
    """Add Gaussian noise with ||noise|| = level * ||b||. Return (b_noisy, delta)."""
    if level < 0:
        raise ValueError("level must be nonnegative")
    b = np.asarray(b, dtype=float)
    noise = np.random.default_rng(seed).standard_normal(b.shape)
    delta = float(level * np.linalg.norm(b))
    return b + delta * noise / np.linalg.norm(noise), delta
