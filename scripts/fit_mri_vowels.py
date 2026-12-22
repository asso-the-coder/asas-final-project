"""Can the movable head reproduce real vowels? Fit it to 29 MRI area functions (Dresden set).

Prints the misfit per vowel and stores the average settings and how they vary together as
the prior of the generic speaker (src/asas/simulator/speakers/male.json).

Usage: python scripts/fit_mri_vowels.py      (run scripts/dvtd_area_functions.py first)
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asas.simulator import acoustics as ac  # noqa: E402
from asas.simulator.anatomy import HI, LO, NAMES, Speaker, MEAN, SD, IX  # noqa: E402

SCALE = {"s1": 1.0, "s2": 0.80}


def fit(shape, speaker):
    """Settings whose area function is closest to a measured one."""
    L, n = shape[0, 0], shape.shape[1] - 1
    x, la = (np.arange(n) + 0.5) / n, np.log(np.maximum(shape[1, 1:], 0.05))

    def r(p):
        a, l, _, _ = speaker.tube(p)
        c = np.cumsum(l[0]) - l[0] / 2
        d = np.interp(x, c / l[0].sum(), np.log(a[0])) - la
        d[:8] *= 0.5
        return np.r_[d, (l[0].sum() - L) / 0.4, (p - MEAN) / SD * 0.35]

    starts = []
    for back, up in ((0, 0), (1, -1), (-1, 1)):
        p = MEAN.copy(); p[IX["body_x"]] += back * SD[1]; p[IX["body_y"]] += up * SD[2]
        starts.append(np.clip(p, LO + 1e-3, HI - 1e-3))
    best = min((least_squares(r, p, bounds=(LO, HI), diff_step=1e-3, x_scale=SD) for p in starts), key=lambda o: o.cost)
    return best.x, float(np.exp(np.sqrt(np.mean(r(best.x)[:n] ** 2))))


def prior(P):
    """Mean and covariance of fitted settings: part measured co-variation, part independent."""
    sd = np.maximum(P.std(0) * 1.2, 0.6 * SD)
    R = np.corrcoef(P.T); R = np.where(np.isfinite(R), R, 0); np.fill_diagonal(R, 1)
    R = 0.6 * R + 0.4 * np.eye(len(sd))
    mean = P.mean(0)
    for q, m, d in (("seal", 0.1, 0.3), ("velum", 0.0, 0.45)):       # not visible in these shapes
        mean[IX[q]], sd[IX[q]] = m, d
    return mean, R * np.outer(sd, sd)


if __name__ == "__main__":
    z = np.load(ROOT / "data/processed/dvtd_area_functions.npz")
    f, P, E = np.arange(50, 5000, 8.0), [], []
    for k in [k for k in z.files if "/" not in k]:
        s = Speaker.load("male", SCALE[k[:2]])
        p, off = fit(z[k], s)
        n = z[k].shape[1] - 1
        fm = [q[0] for q in ac.peaks(f, ac.tract_response(z[k][1, 1:], np.full(n, z[k][0, 0] / n), f), n=3)]
        fg = [q[0] for q in ac.peaks(f, s.response(p, f)[0], n=3)]
        m = min(len(fm), len(fg)); P.append(p); E.append([100 * abs(b / a - 1) for a, b in zip(fm, fg)] + [np.nan] * (3 - m))
        print(f"{k:24s} area off by x{off:.2f}  F(MRI) {np.round(fm).astype(int)}  F(model) {np.round(fg).astype(int)}")
    P = np.array(P)
    print("median formant error %:", np.nanmedian(E, 0).round(1))
    for q, m, d in zip(NAMES, P.mean(0), P.std(0)):
        print(f"  {q:11s} {m:5.2f} +- {d:4.2f}")
    names = [k for k in z.files if "/" not in k]
    np.savez(ROOT / "data/processed/vowel_fits.npz", names=names, p=P)
    mean, cov = prior(P)
    path = ROOT / "src/asas/simulator/speakers/male.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d["prior"] = {q: [round(float(a), 3), round(float(b), 3)] for q, a, b in zip(NAMES, mean, np.sqrt(np.diag(cov)))}
    d["prior_cov"] = np.round(cov, 5).tolist()
    path.write_text(json.dumps(d), encoding="utf-8")
