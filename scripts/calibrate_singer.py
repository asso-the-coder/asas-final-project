"""Learn one singer's habits from a recording made inside the MRI scanner.

Fits sound and MRI tongue outline together on run 1 of Bergevin et al. (2020) and stores
the average settings and how they move together in speakers/t2.json. Runs 2 and 3 stay
untouched, so they can test the result (scripts/validate_mri.py).

Usage: python scripts/calibrate_singer.py
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from asas.simulator import audio, inversion, mri  # noqa: E402
from asas.simulator.anatomy import NAMES, Speaker  # noqa: E402
from validate_mri import movie  # noqa: E402

LAST_RAY = 35       # a dental implant hides the front teeth and tongue tip, so ignore rays there

GAINS = [[1, 1, 1, 1], [1, 1.4, 1.4, 1], [1, 1.8, 1.8, 1], [1, 2.2, 2.2, 1], [0.8, 1.6, 1.6, 1], [1.2, 1.6, 1.6, 1]]


def pick_gain(d, v, r, seen):
    """How wide this singer's throat is for a given midsagittal gap: least joint misfit wins."""
    idx = np.flatnonzero(r.voiced & np.isfinite(seen).any(1))[::5]
    tone = np.r_[0, np.nanmedian(r.nuisance[idx], 0)[1:]]
    frames = [inversion.observe(v.freqs[i], v.level[i], v.floor[i], 4500) for i in idx]
    frames = [inversion.Frame(q.f, q.y - q.B @ tone, q.w, q.B) for q in frames]
    best = None
    for g in GAINS:
        sp = Speaker({**d, "area_gain": g})
        p, _ = inversion._solve(sp, frames, r.p[idx], np.zeros(len(idx) - 1), 8, 1.0, None, seen[idx])
        c = np.mean([((inversion._profile(q) @ (q.y - inversion._db(sp.response(x, q.f)[0]))) ** 2).sum()
                     for q, x in zip(frames, p)])
        e = 10 * np.sqrt(np.nanmean((sp.gaps(p)[0] - seen[idx]) ** 2))
        print(f"  width factors {g}: sound cost {c:.1f}, tongue {e:.2f} mm")
        if best is None or c < best[0]:
            best = (c, g)
    return best[1]


if __name__ == "__main__":
    path = ROOT / "src/asas/simulator/speakers/t2.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    d.pop("prior_cov", None); d.pop("area_gain", None)
    d["prior"] = d.get("start_prior", d["prior"]); d["start_prior"] = d["prior"]
    x = audio.load(movie(1))
    # t2.json was made before the scanner hum was removed (mri.hum_only). The hum had replaced the
    # singer's pitch only from 18.5 to 19.5 s, so the calibration was kept as it was.
    v = audio.analyze(x)
    for turn in range(3):
        sp = Speaker(d)
        m = mri.measure(movie(1), sp, None, mri.scan_interval(x, audio.FS))
        seen = np.full((len(v.t), len(sp.ray_o)), np.nan)
        for (a, b), g in list(zip(m["span"], m["gap"]))[10:]:
            seen[(v.t >= a) & (v.t < b), :LAST_RAY] = g[:LAST_RAY]
        r = inversion.invert(v, sp, seen=seen, prior_w=0.5)
        ok = r.voiced & np.isfinite(seen).any(1)
        if turn == 0:
            d["area_gain"] = pick_gain(d, v, r, seen)
        P = r.p[ok]
        print(f"pass {turn + 1}: sound misfit {np.nanmedian(r.error[ok]):.2f} dB, "
              f"tongue misfit {10 * np.sqrt(np.nanmean((r.gap[ok] - seen[ok]) ** 2)):.1f} mm")
        sd = np.maximum(P.std(0) * 1.2, np.where(sp.sd > 0.3, 0.12, 0.08))
        R = np.corrcoef(P.T); R = np.where(np.isfinite(R), R, 0); np.fill_diagonal(R, 1)
        R = 0.8 * R + 0.2 * np.eye(len(sd))
        d["prior"] = {q: [round(float(a), 3), round(float(b), 3)] for q, a, b in zip(NAMES, P.mean(0), sd)}
        d["prior_cov"] = np.round(R * np.outer(sd, sd), 5).tolist()
    for q, (a, b) in d["prior"].items():
        print(f"  {q:11s} {a:5.2f} +- {b:4.2f}")
    path.write_text(json.dumps(d), encoding="utf-8")
