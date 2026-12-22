"""Direct and iterative regularization methods."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Result:
    """Regularized solution and its diagnostics.

    ``parameter`` is alpha for Tikhonov, the truncation index for TSVD and the
    number of iterations performed for iterative methods.
    ``converged`` is False only if an iterative method was given a noise level
    and did not reach the discrepancy threshold.
    """

    x: np.ndarray
    residual_norm: float
    solution_norm: float
    parameter: float
    converged: bool = True


def check_system(A, b):
    """Validate A and b and return them as float arrays."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if A.ndim != 2 or b.ndim != 1 or A.shape[0] != b.shape[0]:
        raise ValueError("A must be (m, n) and b must be (m,)")
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        raise ValueError("A and b must be finite")
    if not A.any():
        raise ValueError("A must be nonzero")
    return A, b


def _result(A, b, x, parameter, converged=True):
    return Result(
        x,
        float(np.linalg.norm(A @ x - b)),
        float(np.linalg.norm(x)),
        parameter,
        converged,
    )


def tikhonov(A, b, alpha):
    """Minimize ||A x - b||^2 + alpha ||x||^2, with alpha > 0."""
    A, b = check_system(A, b)
    if not alpha > 0:
        raise ValueError("alpha must be positive")
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    x = Vt.T @ (s / (s**2 + alpha) * (U.T @ b))
    return _result(A, b, x, float(alpha))


def tsvd(A, b, k):
    """Truncated SVD solution using the k largest singular values."""
    A, b = check_system(A, b)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    rank = int(np.sum(s > s[0] * max(A.shape) * np.finfo(float).eps))
    if int(k) != k or not 1 <= k <= rank:
        raise ValueError(f"k must be an integer in [1, {rank}] (numerical rank)")
    k = int(k)
    x = Vt[:k].T @ ((U[:, :k].T @ b) / s[:k])
    return _result(A, b, x, k)


def _check_iteration(max_iter, delta, tau):
    if int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if delta is not None and delta < 0:
        raise ValueError("delta must be nonnegative")
    if tau < 1:
        raise ValueError("tau must be at least 1")
    return -1.0 if delta is None else tau * delta


def landweber(A, b, max_iter=1000, step=None, delta: Optional[float] = None, tau=1.1):
    """Landweber iteration x <- x + step * A^T (b - A x), starting from zero.

    If the noise norm ``delta`` is given, stop once ||A x - b|| <= tau * delta.
    The step must lie in (0, 2 / ||A||^2); the default is 1 / ||A||^2.
    """
    A, b = check_system(A, b)
    threshold = _check_iteration(max_iter, delta, tau)
    norm_sq = np.linalg.norm(A, 2) ** 2
    step = 1 / norm_sq if step is None else step
    if not 0 < step < 2 / norm_sq:
        raise ValueError("step must be in (0, 2 / ||A||^2)")
    x = np.zeros(A.shape[1])
    r = b.copy()
    k = 0
    while k < max_iter and np.linalg.norm(r) > threshold:
        x = x + step * (A.T @ r)
        r = b - A @ x
        k += 1
    done = delta is None or bool(np.linalg.norm(r) <= threshold)
    return _result(A, b, x, k, done)


def cgls(A, b, max_iter=100, delta: Optional[float] = None, tau=1.1):
    """Conjugate gradients for the normal equations, starting from zero.

    The iteration count is the regularization parameter. If ``delta`` is given,
    stop once ||A x - b|| <= tau * delta.
    """
    A, b = check_system(A, b)
    threshold = _check_iteration(max_iter, delta, tau)
    x = np.zeros(A.shape[1])
    r = b.copy()
    g = A.T @ r
    p = g.copy()
    gamma = gamma0 = g @ g
    k = 0
    while k < max_iter and np.linalg.norm(r) > threshold:
        if gamma <= np.finfo(float).eps ** 2 * gamma0:
            break
        q = A @ p
        step = gamma / (q @ q)
        x = x + step * p
        r = r - step * q
        g = A.T @ r
        gamma_new = g @ g
        p = g + gamma_new / gamma * p
        gamma = gamma_new
        k += 1
    done = delta is None or bool(np.linalg.norm(r) <= threshold)
    return _result(A, b, x, k, done)
