import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asas import lpc, reflection_to_area  # noqa: E402
from asas.preprocess import pre_emphasis, resample  # noqa: E402
from asas.tube import formants, impulse_response  # noqa: E402


def test_uniform_tube_quarter_wave_formants():
    # 17.5 cm uniform tube: (2k-1) c / 4L = 500, 1500, 2500 Hz (radiation lowers them a little)
    f = formants(np.full(35, 3.0), 0.5)[:3]
    assert np.allclose(f, [500, 1500, 2500], rtol=0.06)


def test_lpc_area_orientation_for_a_like_tube():
    # glottis -> lips: narrow pharynx, wide mouth (/a/-like)
    true = np.array([1.5, 1.0, 0.6, 0.6, 0.8, 2.5, 5, 7, 7, 5.0])
    h = impulse_response(np.repeat(true, 7), 0.25, 40000)
    y = pre_emphasis(resample(h, 40000, 10000))
    _, k, _ = lpc(y[:600] * np.hamming(600), 10)
    a = reflection_to_area(k)  # lips (index 0) -> glottis
    assert a[:3].mean() > 3 * a[-6:].mean()
