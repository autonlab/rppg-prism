"""Shared signal-processing helpers."""

from scipy.linalg import solveh_banded
from functools import lru_cache
import numpy as np

def _edge_main(n: int) -> np.ndarray:
    # main diag of DᵀD: [1, 5, 6,...,6, 5, 1] for n>=4
    if n <= 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.array([0.], dtype=float)
    if n == 2:
        return np.array([1., 1.], dtype=float)
    if n == 3:
        return np.array([1., 5., 1.], dtype=float)
    main = np.empty(n, dtype=float)
    main[0] = 1.0; main[1] = 5.0; main[-2] = 5.0; main[-1] = 1.0
    if n > 4:
        main[2:-2] = 6.0
    return main

@lru_cache(maxsize=None)
def _band_upper(n: int, lam_key: float) -> np.ndarray:
    """
    Upper-band storage for A = I + lam^2 * DᵀD, for solveh_banded (u=2).
    Returns ab with shape (3, n): [2nd super; 1st super; main].
    lam_key is a rounded lambda to make caching reliable for floats.
    """
    lam2 = (lam_key ** 2)
    ab = np.zeros((3, n), dtype=float)

    # 2nd super-diagonal: DᵀD has +1 on the ±2 diagonals
    if n >= 3:
        ab[0, 2:] = lam2  # positions (i, i+2)

    # 1st super-diagonal: DᵀD has -2 at the ends, -4 in the interior
    if n >= 2:
        first = np.empty(n-1, dtype=float)
        if n == 2:
            first[:] = -2.0
        else:
            first[0] = -2.0
            first[-1] = -2.0
            if n > 3:
                first[1:-1] = -4.0
        ab[1, 1:] = lam2 * first  # positions (i, i+1)

    main = 1.0 + lam2 * _edge_main(n)    # main diagonal: I + lam^2 * [1,5,6,...,6,5,1]
    ab[2, :] = main

    return ab

def detrend_whittaker(x: np.ndarray, lam: float, mode: str = "subtract", eps: float = 1e-12) -> np.ndarray:
    """Remove the Whittaker trend using a cached banded system.

    Subtract the trend by default, or divide by the trend plus eps.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return np.zeros_like(x) if mode == "subtract" else np.ones_like(x)        # With <3 points, D has no rows; A=I => x_hat=x

    lam_key = float(np.round(lam, 12))  # stabilize caching for floats
    ab = _band_upper(n, lam_key)
    x_hat = solveh_banded(ab, x, lower=False, check_finite=False, overwrite_b=False)     # solve A x_hat = x  (banded, SPD)

    if mode == "subtract":
        return x - x_hat
    elif mode == "divide":
        return x / (x_hat + eps)
    else:
        raise ValueError("mode must be 'subtract' or 'divide'")

def detrend(input_signal, lambda_value):
    """Subtract the Whittaker trend from a PPG signal."""
    x = np.asarray(input_signal, dtype=float)
    return detrend_whittaker(x, lam=float(lambda_value), mode="subtract")
