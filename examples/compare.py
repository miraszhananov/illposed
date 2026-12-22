"""Compare methods on every test problem with 1% noise."""

import numpy as np

import illposed as ip

for problem in (ip.problems.differentiation, ip.problems.backward_heat, ip.problems.deblurring):
    A, x_true, b = problem(100)
    b_noisy, delta = ip.problems.add_noise(b, 0.01, seed=0)
    solutions = {
        "no regularization": np.linalg.lstsq(A, b_noisy, rcond=None)[0],
        "Tikhonov + discrepancy": ip.tikhonov(A, b_noisy, ip.discrepancy(A, b_noisy, delta)).x,
        "Tikhonov + GCV": ip.tikhonov(A, b_noisy, ip.gcv(A, b_noisy)).x,
        "Tikhonov + L-curve": ip.tikhonov(A, b_noisy, ip.lcurve(A, b_noisy)).x,
        "CGLS": ip.cgls(A, b_noisy, delta=delta).x,
        "Landweber": ip.landweber(A, b_noisy, max_iter=20000, delta=delta).x,
    }
    print(f"\n{problem.__name__}")
    for name, x in solutions.items():
        error = np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
        print(f"  {name:24s} relative error {error:.3g}")
