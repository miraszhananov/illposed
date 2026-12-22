import numpy as np
import pytest

import illposed as ip

PROBLEMS = [ip.problems.differentiation, ip.problems.backward_heat, ip.problems.deblurring]


def error(x, x_true):
    return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)


def noisy(problem, level=0.01, seed=0):
    A, x, b = problem(80)
    b_noisy, delta = ip.problems.add_noise(b, level, seed)
    return A, x, b_noisy, delta


def test_tikhonov_matches_normal_equations():
    rng = np.random.default_rng(1)
    A, b = rng.normal(size=(12, 7)), rng.normal(size=12)
    expected = np.linalg.solve(A.T @ A + 0.3 * np.eye(7), A.T @ b)
    np.testing.assert_allclose(ip.tikhonov(A, b, 0.3).x, expected)


@pytest.mark.parametrize("shape", [(12, 7), (7, 12)])
def test_full_tsvd_and_cgls_match_lstsq(shape):
    rng = np.random.default_rng(2)
    A, b = rng.normal(size=shape), rng.normal(size=shape[0])
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    np.testing.assert_allclose(ip.tsvd(A, b, 7).x, expected, atol=1e-10)
    np.testing.assert_allclose(ip.cgls(A, b).x, expected, atol=1e-8)


def test_landweber_matches_filter_formula():
    rng = np.random.default_rng(3)
    A, b = rng.normal(size=(8, 5)), rng.normal(size=8)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    step = 1 / s[0] ** 2
    expected = Vt.T @ ((1 - (1 - step * s**2) ** 25) / s * (U.T @ b))
    np.testing.assert_allclose(ip.landweber(A, b, max_iter=25).x, expected)


@pytest.mark.parametrize("problem", PROBLEMS)
def test_discrepancy_hits_noise_level(problem):
    A, _, b, delta = noisy(problem)
    alpha = ip.discrepancy(A, b, delta)
    assert ip.tikhonov(A, b, alpha).residual_norm == pytest.approx(delta, rel=1e-6)


@pytest.mark.parametrize("problem", PROBLEMS)
@pytest.mark.parametrize("seed", range(5))
def test_regularization_beats_naive_solution(problem, seed):
    A, x, b, delta = noisy(problem, seed=seed)
    naive = error(np.linalg.lstsq(A, b, rcond=None)[0], x)
    solutions = [
        ip.tikhonov(A, b, ip.discrepancy(A, b, delta)),
        ip.tikhonov(A, b, ip.gcv(A, b)),
        ip.cgls(A, b, delta=delta),
        ip.landweber(A, b, max_iter=20000, delta=delta),
    ]
    for solution in solutions:
        assert solution.converged
        assert error(solution.x, x) < min(0.35, naive)


@pytest.mark.parametrize("problem", [ip.problems.backward_heat, ip.problems.deblurring])
@pytest.mark.parametrize("seed", range(5))
def test_lcurve_on_severely_illposed_problems(problem, seed):
    # Mildly ill-posed problems are excluded: the L-curve undersmooths there.
    A, x, b, _ = noisy(problem, seed=seed)
    assert error(ip.tikhonov(A, b, ip.lcurve(A, b)).x, x) < 0.35


def test_error_decreases_with_noise():
    errors = []
    for level in (1e-1, 1e-2, 1e-3):
        A, x, b, delta = noisy(ip.problems.differentiation, level)
        errors.append(error(ip.tikhonov(A, b, ip.discrepancy(A, b, delta)).x, x))
    assert errors[0] > errors[1] > errors[2]


def test_unreached_discrepancy_is_reported():
    A, _, b, delta = noisy(ip.problems.differentiation)
    assert not ip.landweber(A, b, max_iter=1, delta=delta).converged


def test_invalid_input():
    A, b = np.eye(3), np.ones(3)
    with pytest.raises(ValueError):
        ip.tikhonov(A, b, 0)
    with pytest.raises(ValueError):
        ip.tikhonov(A, np.ones(4), 1)
    with pytest.raises(ValueError):
        ip.tsvd(A, b, 4)
    with pytest.raises(ValueError):
        ip.landweber(A, b, step=3)
    with pytest.raises(ValueError):
        ip.discrepancy(A, b, 100)
