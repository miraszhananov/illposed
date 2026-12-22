"""Rules for choosing the Tikhonov parameter alpha."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .methods import check_system


def _spectral(A, b):
    A, b = check_system(A, b)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    beta = U.T @ b
    outside = float(np.sum((b - U @ beta) ** 2))
    return s, beta, outside, A.shape[0]


def _residual_sq(alpha, s, beta, outside):
    return np.sum((alpha / (s**2 + alpha) * beta) ** 2) + outside


def _log_grid(s, n):
    # Below the smallest significant singular value there is nothing left to
    # regularize, and the L-curve has spurious corners there.
    lowest = max(s[-1], s[0] * 16 * np.finfo(float).eps)
    return np.linspace(2 * np.log(lowest), 2 * np.log(s[0]), n)


def discrepancy(A, b, delta, tau=1.0):
    """Morozov principle: alpha such that ||A x_alpha - b|| = tau * delta.

    ``delta`` is the norm of the noise in b.
    """
    if not delta > 0 or tau < 1:
        raise ValueError("delta must be positive and tau at least 1")
    s, beta, outside, _ = _spectral(A, b)
    target = tau * delta

    def gap(t):
        return np.sqrt(_residual_sq(np.exp(t), s, beta, outside)) - target

    low = np.log(s[0] ** 2 * 1e-30)
    high = np.log(s[0] ** 2 * 1e15)
    if gap(low) >= 0 or gap(high) <= 0:
        raise ValueError("no alpha satisfies the discrepancy principle for this delta")
    return float(np.exp(brentq(gap, low, high)))


def gcv(A, b, gamma=1.4, n_grid=200):
    """Generalized cross-validation. Does not need the noise level.

    ``gamma=1`` is the classical criterion, which occasionally undersmooths
    badly on small samples. ``gamma > 1`` counts each degree of freedom gamma
    times to make this less likely; 1.4 is a common choice.
    """
    if gamma < 1:
        raise ValueError("gamma must be at least 1")
    s, beta, outside, m = _spectral(A, b)

    def score(t):
        alpha = np.exp(t)
        # m - trace(influence matrix), written without cancellation
        trace = (m - len(s)) + np.sum(alpha / (s**2 + alpha))
        trace -= (gamma - 1) * np.sum(s**2 / (s**2 + alpha))
        if trace <= 0:
            return np.inf
        return np.log(_residual_sq(alpha, s, beta, outside)) - 2 * np.log(trace)

    grid = _log_grid(s, n_grid)
    i = int(np.argmin([score(t) for t in grid]))
    bounds = (grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)])
    return float(np.exp(minimize_scalar(score, bounds=bounds, method="bounded").x))


def lcurve(A, b, n_grid=200):
    """Point of maximum curvature of the L-curve. Does not need the noise level.

    This is a heuristic without convergence guarantees. It tends to undersmooth,
    especially on mildly ill-posed problems such as numerical differentiation.
    """
    s, beta, outside, _ = _spectral(A, b)
    grid = _log_grid(s, n_grid)
    alphas = np.exp(grid)
    rho = np.array([0.5 * np.log(_residual_sq(a, s, beta, outside)) for a in alphas])
    eta = np.array([0.5 * np.log(np.sum((s / (s**2 + a) * beta) ** 2)) for a in alphas])
    dr, de = np.gradient(rho, grid), np.gradient(eta, grid)
    d2r, d2e = np.gradient(dr, grid), np.gradient(de, grid)
    curvature = (dr * d2e - d2r * de) / (dr**2 + de**2) ** 1.5
    return float(alphas[2 + int(np.argmax(curvature[2:-2]))])
