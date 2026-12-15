"""Dual-spline smoothing implementations."""

from typing import Literal

import numba
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import _dierckx, make_smoothing_spline, BSpline
import scipy.linalg
import scipy.sparse

def whittaker(x: ArrayLike, smoothness: float) -> NDArray:
    """Applies Whittaker smoothing using an efficient banded matrix solver.

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        One-dimensional array of signal values to be smoothed.
    smoothness : float
        The smoothness parameter (non-negative). A higher value results in a
        smoother curve. A lower value results in a curve that closely follows
        the input data. It should be greater than or equal to zero.
    
    Returns
    -------
    smoothed : ndarray of shape (n_samples,)
        The smoothed signal.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)

    # Construct the second-order difference matrix $D$
    D = scipy.sparse.diags(
        diagonals=[1, -2, 1],
        offsets=[0, 1, 2],
        shape=(n - 2, n),
    ).toarray()

    # Construct the banded matrix: $A = I + \lambda^2 D^T D$
    A = np.identity(n) + smoothness**2 * np.dot(D.T, D)

    # Convert $A$ into banded form for efficient solving.
    # Because $D$ has two non-zero upper diagonals and no non-zero lower
    # diagonals, $A$ would have two non-zero upper and lower diagonals.
    bands = np.zeros((5, n))
    bands[0, 2:] = np.diag(A, k=2)
    bands[1, 1:] = np.diag(A, k=1)
    bands[2] = np.diag(A, k=0)
    bands[3, :-1] = np.diag(A, k=-1)
    bands[4, :-2] = np.diag(A, k=-2)

    return scipy.linalg.solve_banded((2, 2), bands, x)

def smooth_spline(x: ArrayLike, smoothness: float) -> NDArray:
    """Applies smoothing spline to the input data.

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        One-dimensional array of signal values to be smoothed.
    smoothness : float
        The smoothness parameter (non-negative). A higher value results in a
        smoother curve. A lower value results in a curve that closely follows
        the input data. It should be greater than or equal to zero.
    
    Returns
    -------
    smoothed : ndarray of shape (n_samples,)
        The smoothed signal.
    """
    t = np.arange(len(x))
    x = np.asarray(x, dtype=np.float64)
    return make_smoothing_spline(t, x, lam=smoothness)(t)

    
def low_high_pred(
    x: ArrayLike, 
    params: tuple[float, float],
    method: Literal['whittaker', 'spline'] = 'whittaker',
) -> NDArray:
    x = np.asarray(x, dtype=np.float64)
    if method == 'whittaker':
        result = whittaker(x, params[1]) - whittaker(x, params[0])
    else:  # method == 'spline'
        t = np.arange(len(x))
        result = (
            smooth_spline(x, params[1]) - smooth_spline(x, params[0])
        )
    return result


class LoHiMethods:
    """A wrapper to provide some caching for the parameters.
    """
    def __init__(self, timestamps: np.ndarray, signal: np.ndarray):
        self.timestamps = timestamps
        self.signal = signal
        self._init_cache()
    
    def _init_cache(self):
        self.whittaker_cache: dict[float, np.ndarray] = {}
        self.smooth_spline_cache: dict[float, np.ndarray] = {}
    
    def clear_cache(self):
        self.whittaker_cache.clear()
        self.smooth_spline_cache.clear()
    
    def whittaker(self, param: float) -> np.ndarray:
        if param not in self.whittaker_cache:
            self.whittaker_cache[param] = whittaker(
                self.signal,
                smoothness=param,
            )
        return self.whittaker_cache[param]
    
    def smooth_spline(self, param: float) -> np.ndarray:
        if param not in self.smooth_spline_cache:
            self.smooth_spline_cache[param] = make_smoothing_spline(
                self.timestamps,
                self.signal,
                lam=param,
            )(self.timestamps)
        return self.smooth_spline_cache[param]
    
    def whittaker_diff(self, p0: float, p1: float) -> np.ndarray:
        return self.whittaker(p1) - self.whittaker(p0)
    
    def smooth_spline_diff(self, p0: float, p1: float) -> np.ndarray:
        return self.smooth_spline(p1) - self.smooth_spline(p0)


class FastDualSpline:
    """
    We are essentially solving for $c$ in the equation:
        (X + λ * P) * c = signal
    where $c$ is the coefficients of the B-spline basis functions.
    But the design matrix $X$ and the penalty matrix $P$ are only dependent on
    the timestamps. This allows us to precompute them upon initialization.
    Splines can then be computed efficiently for different smoothness parameters
    $λ$.
    """

    def __init__(self, timestamps: np.ndarray, signal: np.ndarray):
        self.timestamps = timestamps
        self.signal = signal
        self.initialize_timestamps_derived()
        self._init_cache()
    
    def _init_cache(self):
        self._cache: dict[float, np.ndarray] = {}  # lambda value -> smoothed signal
    
    def clear_cache(self):
        self._cache.clear()

    @staticmethod
    @numba.njit(numba.float64[:](numba.float64[:]), fastmath=True)
    def _coeff_of_divided_diff(x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        res = np.zeros(n)
        for i in range(n):
            pp = 1.0
            for k in range(n):
                if k != i:
                    pp *= (x[i] - x[k])
            res[i] = 1.0 / pp
        return res

    def initialize_timestamps_derived(self):
        """
        Not fully optimized, but this is only called once per instance.

        It will initialize the design matrix `self._design_mat`, the penalty
        matrix `self._penalty_mat`, and the knot vector `self._knot_vector`.
        """
        x = self.timestamps
        n = len(x)

        # Create knot vector
        t = np.r_[[x[0]] * 3, x, [x[-1]] * 3]

        # Build design matrix in B-spline basis using scipy's internal function
        k = 3
        nt = len(t) - k - 1

        # Use scipy's internal colocation matrix builder
        ab = np.zeros((3 * k + 1, nt), dtype=np.float64, order='F')
        def apply_dierckx(x, t, k, ab):
            _dierckx._coloc(x[:-1], t, k, ab.T, k)
        apply_dierckx(x, t, k, ab)  # updates `ab` in place
        ab = ab[-k - (k + 1) % 2:, :]

        self._basis_mat = BSpline.design_matrix(x, t, k).toarray()
        X_bspl = self._basis_mat
        X = np.zeros((5, n))

        for i in range(1, 4):
            for j in range(2, n - 2):
                X[i, j] = X_bspl[j - 2 + i, j + 1]

        # First elements
        X[1, 1] = X_bspl[0, 0]
        X[2, :2] = (
            (x[2] + x[1] - 2 * x[0]) * X_bspl[0, 0],
            X_bspl[1, 1] + X_bspl[1, 2]
        )
        X[3, :2] = ((x[2] - x[0]) * X_bspl[1, 1], X_bspl[2, 2])

        # Last elements
        X[1, -2:] = (X_bspl[-3, -3], (x[-1] - x[-3]) * X_bspl[-2, -2])
        X[2, -2:] = (
            X_bspl[-2, -3] + X_bspl[-2, -2],
            (2 * x[-1] - x[-2] - x[-3]) * X_bspl[-1, -1]
        )
        X[3, -2] = X_bspl[-1, -1]

        penalty = np.zeros((5, n))
        penalty[2:, 0] = self._coeff_of_divided_diff(x[:3])
        penalty[1:, 1] = self._coeff_of_divided_diff(x[:4])
        for j in range(2, n - 2):
            penalty[:, j] = (x[j+2] - x[j-2]) * self._coeff_of_divided_diff(x[j-2:j+3])
        penalty[:-1, -2] = -self._coeff_of_divided_diff(x[-4:])
        penalty[:-2, -1] = self._coeff_of_divided_diff(x[-3:])
        penalty *= 6

        # Update instance variables
        self._penalty_mat = penalty
        self._design_mat = X
        self._knot_vector = np.r_[[x[0]] * 3, x, [x[-1]] * 3]
    
    @staticmethod
    @numba.njit(numba.float64[:](numba.float64[:], numba.float64[:]), fastmath=True)
    def _b_spline_coefficients(c: np.ndarray, t: np.ndarray) -> np.ndarray:
        # Extract boundary values (keeping as scalars since 1-element array ops = scalar ops)
        c0 = c[0]
        c1 = c[1] 
        cm0 = c[-1]  # Last element
        cm1 = c[-2]  # Second to last element
        
        # Calculate boundary extensions
        left_ext1 = c0 * (t[5] + t[4] - 2 * t[3]) + c1
        left_ext2 = c0 * (t[5] - t[3]) + c1
        right_ext1 = cm0 * (t[-4] - t[-6]) + cm1      # Keep negative indexing!
        right_ext2 = cm0 * (2 * t[-4] - t[-5] - t[-6]) + cm1  # Keep negative indexing!
        
        # Create result array
        n_middle = len(c) - 2  # c[1:-1] has len(c)-2 elements
        result_size = 2 + n_middle + 2  # 2 left + middle + 2 right
        result = np.empty(result_size, dtype=numba.float64)
        
        # Fill the array
        result[0] = left_ext1
        result[1] = left_ext2
        
        # Copy middle coefficients c[1:-1]
        for i in range(n_middle):
            result[2 + i] = c[1 + i]
        
        result[-2] = right_ext1
        result[-1] = right_ext2
        
        return result
    
    def make_smoothing_spline(self, param: float) -> np.ndarray:
        c = scipy.linalg.solve_banded((2, 2), self._design_mat + param * self._penalty_mat, self.signal)
        c_ = self._b_spline_coefficients(c, self._knot_vector)
        return np.dot(self._basis_mat, c_)
    
    def smooth_spline(self, param: float) -> np.ndarray:
        if param not in self._cache:
            self._cache[param] = self.make_smoothing_spline(param)
        return self._cache[param]
    
    def smooth_spline_diff(self, p0: float, p1: float) -> np.ndarray:
        return self.smooth_spline(p1) - self.smooth_spline(p0)
