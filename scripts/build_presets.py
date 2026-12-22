"""Starting shapes for the Explore tab: four MRI vowels, and T2's own postures in run 1.

Usage: python scripts/build_presets.py   (after dvtd_area_functions.py and validate_mri.py 1)
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from asas.simulator.anatomy import Speaker  # noqa: E402
from fit_mri_vowels import fit  # noqa: E402

if __name__ == "__main__":
    out = []
    z, sp = np.load(ROOT / "data/processed/dvtd_area_functions.npz"), Speaker.load("male")
    for k, label in (("s1-22-ehe-schwa", "Neutral vowel (uh)"), ("s1-01-bahn-tense-a", "Vowel /a/ (ah)"),
                     ("s1-03-tiere-tense-i", "Vowel /i/ (ee)"), ("s1-05-bude-tense-u", "Vowel /u/ (oo)")):
        out.append(dict(name=k[3:5] + k[-1], label=label, speaker="male", p=np.round(fit(z[k], sp)[0], 3).tolist()))
    r = np.load(ROOT / "data/processed/mri_compare_run1.npz")
    at = np.array([np.nanmedian(r["p"][(r["tp"] > t - 0.14) & (r["tp"] < t + 0.14)], 0) for t in r["t"]])
    for lo, hi, label in ((1250, 1330, "Overtone singing, low note (8 x pitch)"), (1390, 1500, "Overtone singing, 9 x pitch"),
                          (1880, 2000, "Overtone singing, high note (12 x pitch)")):
        m = r["ok"] & (r["whistle"] > lo) & (r["whistle"] < hi) & (r["t"] > 8)
        out.append(dict(name=f"sygyt{lo}", label=label, speaker="t2", p=np.round(np.nanmedian(at[m], 0), 3).tolist()))
    (ROOT / "src/asas/simulator/speakers/presets.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(len(out), "presets")
