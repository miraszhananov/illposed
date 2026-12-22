# illposed

[Русская версия](README.ru.md)

A small Python library of regularization methods for linear ill-posed problems
`A x = b`, where `b` is known only with noise and the direct solution is useless.

**Methods:** Tikhonov, truncated SVD, Landweber iteration, CGLS.
**Parameter choice:** discrepancy principle (Morozov), GCV, L-curve.
**Test problems:** numerical differentiation, backward heat equation, 1-D deblurring.

## Install

```bash
git clone https://github.com/miraszhananov/illposed.git
cd illposed
pip install -e ".[test]"
```

## Example

```python
import illposed as ip

A, x_true, b = ip.problems.backward_heat(100)
b_noisy, delta = ip.problems.add_noise(b, level=0.01, seed=0)

alpha = ip.discrepancy(A, b_noisy, delta)
x = ip.tikhonov(A, b_noisy, alpha).x
```

## Results

Relative error of the solution, n = 100, 1% noise, one noise sample
(`python examples/compare.py`):

| Method | Differentiation | Backward heat | Deblurring |
|---|---|---|---|
| No regularization | 16 | 3.1e9 | 3.1e10 |
| Tikhonov + discrepancy | 0.053 | 0.011 | 0.025 |
| Tikhonov + GCV | 0.082 | 0.019 | 0.043 |
| Tikhonov + L-curve | 0.446 | 0.038 | 0.166 |
| CGLS | 0.039 | 0.009 | 0.018 |
| Landweber | 0.036 | 0.016 | 0.018 |

## Limitations

- Dense matrices only; the direct methods compute a full SVD.
- If the noise level is known, prefer the discrepancy principle. GCV can still
  occasionally undersmooth (seen on the backward heat problem), and the L-curve
  is unreliable on mildly ill-posed problems such as differentiation.
- The test problems generate data with the same matrix used for inversion, so
  errors on real data will be larger.

## Contributing

Bug reports, new test problems and methods are welcome. Run `pytest` before
opening a pull request.

## References

- P. C. Hansen, *Rank-Deficient and Discrete Ill-Posed Problems*, SIAM, 1998.
- H. W. Engl, M. Hanke, A. Neubauer, *Regularization of Inverse Problems*, Kluwer, 1996.
- A. N. Tikhonov, V. Y. Arsenin, *Solutions of Ill-Posed Problems*, Winston, 1977.

MIT license.
