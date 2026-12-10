import os
import sys

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asas import frame_signal, levinson_durbin, lpc, autocorrelation  # noqa: E402


def test_levinson_matches_toeplitz_solve():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1024)
    r = autocorrelation(x, 10)
    a, k, err = levinson_durbin(r, 10)
    expected = solve_toeplitz(r[:-1], -r[1:])
    np.testing.assert_allclose(a[1:], expected, rtol=1e-8)
    assert np.all(np.abs(k) < 1)
    assert 0 < err < r[0]


def test_lpc_recovers_ar_process():
    rng = np.random.default_rng(1)
    true_a = np.array([1.0, -1.3, 0.8])
    x = lfilter([1.0], true_a, rng.standard_normal(50000))
    a, _, _ = lpc(x, 2)
    np.testing.assert_allclose(a, true_a, atol=0.02)


def test_frame_signal_shape():
    frames = frame_signal(np.arange(1000), frame_len=256, hop=128)
    assert frames.shape[1] == 256
    assert (frames.shape[0] - 1) * 128 + 256 >= 1000
