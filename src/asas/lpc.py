"""Linear prediction via the autocorrelation method and Levinson-Durbin recursion.

Convention: the prediction-error filter is A(z) = 1 + a[1] z^-1 + ... + a[p] z^-p,
so the all-pole synthesis filter is 1 / A(z).
"""
import numpy as np


def autocorrelation(x, order):
    """Biased autocorrelation r[0..order] of a (windowed) frame."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    return np.array([np.dot(x[: n - k], x[k:]) for k in range(order + 1)])


def levinson_durbin(r, order):
    """Solve the Toeplitz normal equations.

    Returns (a, k, err): a = [1, a1, ..., ap], reflection coefficients k[0..p-1],
    and final prediction-error power.
    """
    r = np.asarray(r, dtype=float)
    a = np.zeros(order + 1)
    a[0] = 1.0
    k = np.zeros(order)
    err = r[0]
    if err <= 0:
        return a, k, 0.0
    for i in range(1, order + 1):
        acc = r[i] + np.dot(a[1:i], r[i - 1:0:-1])
        ki = -acc / err
        k[i - 1] = ki
        a[1:i] = a[1:i] + ki * a[i - 1:0:-1]
        a[i] = ki
        err *= 1.0 - ki * ki
    return a, k, err


def lpc(frame, order):
    """LPC coefficients, reflection coefficients and gain for one frame."""
    r = autocorrelation(frame, order)
    a, k, err = levinson_durbin(r, order)
    return a, k, np.sqrt(max(err, 0.0))


def reflection_to_area(k, a_lips=1.0):
    """Lossless-tube area function from reflection coefficients.

    Uses A[i+1] / A[i] = (1 - k[i]) / (1 + k[i]), going from the lips (index 0)
    towards the glottis, with k as returned by `levinson_durbin` (k_i = -acc/err).
    Checked against a known /a/-like tube (tests/test_tube.py): this sign gives a
    wide mouth and a narrow pharynx; the opposite sign inverts the tube.
    """
    k = np.asarray(k, dtype=float)
    areas = np.empty(len(k) + 1)
    areas[0] = a_lips
    for i, ki in enumerate(k):
        areas[i + 1] = areas[i] * (1 - ki) / (1 + ki)
    return areas
