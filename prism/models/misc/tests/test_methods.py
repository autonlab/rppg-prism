import itertools
from time import perf_counter

import numpy as np
import pytest

from prism.models.misc import FastDualSpline, LoHiMethods

@pytest.mark.repeat(5)
def test_smoke(rand: np.random.RandomState):
    timestamps = np.linspace(0, 30, 30 * 30)
    coeff = rand.uniform(0.2, 2)
    y = np.sin(coeff * timestamps) + 0.5 * rand.randn(len(timestamps))

    slow_dsa = LoHiMethods(timestamps, y)
    fast_dsa = FastDualSpline(timestamps, y)

    lam_grids = 10**np.linspace(-5, 5, 50)
    t0 = perf_counter()
    slow_results = []
    for p0, p1 in itertools.combinations(lam_grids, 2):
        if p0 >= p1:
            continue
        slow_results.append(slow_dsa.smooth_spline_diff(p0, p1))
    slow_duration = perf_counter() - t0

    t0 = perf_counter()
    fast_results = []
    for p0, p1 in itertools.combinations(lam_grids, 2):
        if p0 >= p1:
            continue
        fast_results.append(fast_dsa.smooth_spline_diff(p0, p1))
    fast_duration = perf_counter() - t0

    assert np.allclose(slow_results, fast_results)
    assert fast_duration < slow_duration
