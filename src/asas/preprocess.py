"""Pre-processing helpers for LPC analysis."""
from math import gcd

import numpy as np
from scipy.signal import resample_poly


def pre_emphasis(x, coef=0.97):
    """y[n] = x[n] - coef * x[n-1]: cancels the glottal + lip-radiation tilt."""
    x = np.asarray(x, dtype=float)
    return np.append(x[0], x[1:] - coef * x[:-1])


def resample(x, fs, fs_out):
    """Polyphase resampling from fs to fs_out (integers)."""
    g = gcd(int(fs), int(fs_out))
    return resample_poly(np.asarray(x, dtype=float), int(fs_out) // g, int(fs) // g)


def to_mono(x):
    x = np.asarray(x, dtype=float)
    return x if x.ndim == 1 else x.mean(axis=1)
