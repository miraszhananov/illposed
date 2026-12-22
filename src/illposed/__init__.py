"""Regularization methods for linear ill-posed problems A x = b."""

from . import problems
from .methods import Result, cgls, landweber, tikhonov, tsvd
from .parameters import discrepancy, gcv, lcurve

__version__ = "0.1.0"
__all__ = [
    "Result",
    "cgls",
    "discrepancy",
    "gcv",
    "landweber",
    "lcurve",
    "problems",
    "tikhonov",
    "tsvd",
]
