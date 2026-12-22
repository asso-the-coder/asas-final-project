"""Does the shape estimated from sound match the MRI taken at the same time?

The singer's fixed frame and neutral tongue come from one image of run 1. Everything else
is estimated from the sound track alone. Runs 2 and 3 were not used for any tuning.

Usage: python scripts/validate_mri.py [run ...]      (needs data/raw/bergevin2020)
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asas.simulator import audio, inversion, mri  # noqa: E402
from asas.simulator.anatomy import Speaker  # noqa: E402

MOVIE = ROOT / "data/raw/bergevin2020/MRImoviesC/MRImoviesC"
REGIONS = {"throat": (2, 15), "uvula": (15, 24), "palate": (24, 38)}      # ray ranges


def movie(run):
    return MOVIE / f"DynamicRun{run}S.mov"


def compare(run, speaker, reference=None, **kw):
    x = audio.load(movie(run))
    scan = mri.scan_interval(x, audio.FS)
    m = mri.measure(movie(run), speaker, reference, scan)
    v = audio.analyze(x, noise=mri.hum_only(x, audio.FS, scan))
    r = inversion.invert(v, speaker, **kw)
    est, sd, ok, whistle = [], [], [], []
    for a, b in m["span"]:
        k = (r.t >= a) & (r.t < b) & r.voiced
        ok.append(k.sum() >= 2)
        est.append(np.nanmean(np.maximum(r.gap[k], 0), 0) if k.any() else np.full(len(speaker.ray_o), np.nan))
        sd.append(np.nanmean(r.gap_sd[k], 0) if k.any() else np.full(len(speaker.ray_o), np.nan))
        w = [f[(f > 1000) & (f < 2300)][np.argmax(l[(f > 1000) & (f < 2300)])]
             for f, l, u in zip(v.freqs, v.level, k) if u]
        whistle.append(np.median(w) if w else np.nan)
    ok = np.array(ok) & (np.arange(len(ok)) >= 10)           # the first images are too bright to trace
    return dict(run=run, mri=m, voice=v, result=r, ok=ok, est=np.array(est), sd=np.array(sd),
                true=m["gap"], whistle=np.array(whistle))


def report(c, speaker):
    neutral = np.maximum(speaker.gaps(speaker.mean)[0][0], 0)
    ok, out = c["ok"], {"run": c["run"], "images": int(c["ok"].sum()),
                        "misfit_dB": round(float(np.nanmedian(c["result"].error)), 2)}
    for name, (a, b) in REGIONS.items():
        T, E = c["true"][ok, a:b], c["est"][ok, a:b]
        t, e = np.nanmean(T, 1), np.nanmean(E, 1)
        k = np.isfinite(t) & np.isfinite(e)
        out[name] = dict(
            error_mm=round(10 * float(np.sqrt(np.nanmean((E - T) ** 2))), 2),
            neutral_mm=round(10 * float(np.sqrt(np.nanmean((neutral[a:b] - T) ** 2))), 2),
            motion_corr=round(float(np.corrcoef(t[k], e[k])[0, 1]), 2),
            mri_vs_pitch=round(float(np.corrcoef(t[k], c["whistle"][ok][k])[0, 1]), 2),
            est_vs_pitch=round(float(np.corrcoef(e[k], c["whistle"][ok][k])[0, 1]), 2))
    a, b = 2, 38
    d = c["est"][ok, a:b] - c["true"][ok, a:b]
    out["all_error_mm"] = round(10 * float(np.sqrt(np.nanmean(d**2))), 2)
    out["all_neutral_mm"] = round(10 * float(np.sqrt(np.nanmean((neutral[a:b] - c["true"][ok, a:b]) ** 2))), 2)
    out["within_2sd"] = round(float(np.nanmean(np.abs(d) < 2 * c["sd"][ok, a:b])), 2)
    return out


def baselines(run):
    """Two simpler guesses for a held-out run, both taught by the MRI of run 1:
    always its mean shape, and a straight line from whistle pitch to each gap."""
    a, b = (np.load(ROOT / f"data/processed/mri_compare_run{r}.npz") for r in (1, run))
    x, y = np.log2(a["whistle"][a["ok"]] / 1500), a["true"][a["ok"]]
    u, true = np.log2(b["whistle"][b["ok"]] / 1500), b["true"][b["ok"]]
    line = np.full(true.shape, np.nan)
    for j in range(true.shape[1]):
        k = np.isfinite(y[:, j]) & np.isfinite(x)
        if k.sum() > 10:
            line[:, j] = np.polyval(np.polyfit(x[k], y[k, j], 1), u)
    err = lambda g: round(10 * float(np.sqrt(np.nanmean((g[:, 2:38] - true[:, 2:38]) ** 2))), 2)
    return dict(run=run, simulator_mm=err(b["est"][b["ok"]]), run1_mean_shape_mm=err(np.tile(np.nanmean(y, 0), (len(true), 1))),
                line_from_whistle_pitch_mm=err(line))


if __name__ == "__main__":
    runs = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    sp = Speaker.load("t2")
    ref = mri.measure(movie(1), sp)["mean"]
    rows = []
    for r in runs:
        c = compare(r, sp, None if r == 1 else ref)
        rows.append(report(c, sp)); print(json.dumps(rows[-1], indent=None))
        np.savez_compressed(ROOT / f"data/processed/mri_compare_run{r}.npz", t=c["mri"]["t"], true=c["true"],
                            est=c["est"], sd=c["sd"], ok=c["ok"], whistle=c["whistle"], p=c["result"].p,
                            tp=c["result"].t, error=c["result"].error)
    if (ROOT / "data/processed/mri_compare_run1.npz").is_file():
        for r in runs:
            if r != 1:
                print(json.dumps(baselines(r)))
