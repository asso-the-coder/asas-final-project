"""Does the generic model recover vowel shapes of people it has never seen?

The Dresden set has a voice recording and a 3-D MRI airway for the same vowel and speaker.
We estimate the tract from the recording and compare area functions. When one subject is
tested, the prior comes from the other subject only.

Usage: python scripts/validate_vowels.py     (run dvtd_area_functions.py and fit_mri_vowels.py first)
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from asas.simulator import audio, inversion  # noqa: E402
from asas.simulator.anatomy import NAMES, Speaker  # noqa: E402
from fit_mri_vowels import prior  # noqa: E402

SPEAKERS = ROOT / "src/asas/simulator/speakers"
X = np.linspace(0.12, 0.96, 60)          # position along the tract, above the larynx tube


def leave_out(subject, fits):
    """Generic speaker whose prior ignores `subject`."""
    d = json.loads((SPEAKERS / "male.json").read_text(encoding="utf-8"))
    mean, cov = prior(fits["p"][[not n.startswith(subject) for n in fits["names"]]])
    d.update(name=f"male-without-{subject}", prior={q: [m, s] for q, m, s in zip(NAMES, mean, np.sqrt(np.diag(cov)))},
             prior_cov=cov.tolist())
    path = ROOT / f"data/processed/{d['name']}.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return str(path)


def profile(area, length):
    c = (np.cumsum(length) - length / 2) / length.sum()
    return np.interp(X, c, np.log(area))


if __name__ == "__main__":
    z, fits = np.load(ROOT / "data/processed/dvtd_area_functions.npz"), np.load(ROOT / "data/processed/vowel_fits.npz")
    rows = []
    for subject in ("s1", "s2"):
        name = leave_out(subject, fits)
        names = [k for k in z.files if k.startswith(subject) and "/" not in k]
        voices = []
        for k in names:
            f = next((ROOT / f"data/raw/dvtd/subject-{subject[1]}/{k}").glob("*reference-sound.wav"))
            voices.append(audio.analyze(audio.load(f), hop=0.05))
        # one size for the speaker, from all vowels together
        cost = sum(inversion.estimate_scale(v, name, limit=8)[1] for v in voices)
        scales = np.arange(0.74, 1.121, 0.02)
        size = float(scales[np.argmin(cost)])
        sp = Speaker.load(name, size)
        a, l, _, _ = sp.tube(sp.mean); neutral = profile(a[0], l[0])
        true_len = np.mean([z[k][0, 0] for k in names])
        print(f"{subject}: tract size {size:.2f}; model length {l.sum():.1f} cm, MRI average {true_len:.1f} cm")
        for k, v in zip(names, voices):
            r = inversion.invert(v, sp)
            p = np.nanmedian(r.p, 0)
            a, l, _, _ = sp.tube(p)
            est = profile(a[0], l[0])
            n = z[k].shape[1] - 1
            true = profile(np.maximum(z[k][1, 1:], 0.05), np.full(n, z[k][0, 0] / n))
            e, b = np.sqrt(np.mean((est - true) ** 2)), np.sqrt(np.mean((neutral - true) ** 2))
            c = np.corrcoef(est, true)[0, 1]
            tight = lambda q: X[np.argmin(q[8:-6]) + 8] * 100
            rows.append((k, c, np.corrcoef(neutral, true)[0, 1], e, b, abs(tight(est) - tight(true)), np.nanmedian(r.error)))
            print(f"  {k:24s} shape correlation {c:5.2f} (average shape {rows[-1][2]:5.2f})  area off by x{np.exp(e):.2f} "
                  f"(average shape x{np.exp(b):.2f})  narrowest place {tight(est):3.0f}% vs MRI {tight(true):3.0f}%  misfit {rows[-1][6]:.1f} dB", flush=True)
    q = np.array([r[1:] for r in rows], float)
    print(f"\n{len(q)} vowels, median: shape correlation {np.median(q[:, 0]):.2f} (average shape {np.median(q[:, 1]):.2f}), "
          f"area off by x{np.exp(np.median(q[:, 2])):.2f} (average shape x{np.exp(np.median(q[:, 3])):.2f}), "
          f"narrowest place off by {np.median(q[:, 4]):.0f}% of the tract; better than the average shape in {np.sum(q[:, 2] < q[:, 3])}/{len(q)}")
    (ROOT / "data/processed/vowel_validation.json").write_text(json.dumps(rows))
