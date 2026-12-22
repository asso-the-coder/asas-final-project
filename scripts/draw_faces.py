"""Store hand-traced face outlines (skin, nose, hard palate top) with each speaker.

Traced on MRI: subject 1 of the Dresden set (schwa, mid slice) and run 1 of Bergevin et al.
They are for drawing only and do not affect the sound.
"""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1] / "src/asas/simulator/speakers"


def cm(points, origin, px):
    p = np.array(points, float)
    return np.round(np.stack([(p[:, 0] - origin[0]) / px, (origin[1] - p[:, 1]) / px], 1), 2).tolist()


def store(name, origin, px, **parts):
    f = HERE / f"{name}.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["profile"] = {k: cm(v, origin, px) for k, v in parts.items()}
    f.write_text(json.dumps(d), encoding="utf-8")


store("male", (84, 228), 25.06,
      face=[(88, -30), (82, 20), (66, 68), (40, 100), (16, 126), (12, 138), (24, 150), (37, 160), (46, 176), (49, 192)],
      chin=[(60, 250), (66, 268), (74, 286), (75, 305), (80, 326), (92, 345), (112, 360), (145, 374), (184, 386), (222, 393)],
      neck=[(234, 412), (238, 445), (246, 485), (258, 560)],
      nasal=[(27, 146), (46, 152), (70, 158), (118, 163), (160, 166), (210, 166), (262, 165), (288, 176), (303, 205),
             (318, 222), (322, 200), (308, 165), (292, 136), (262, 118), (225, 104), (180, 92), (120, 82), (70, 92), (42, 122)],
      velum_top=[(262, 165), (288, 176), (300, 200), (297, 222)],
      trachea=[(262, 440), (285, 560), (352, 560), (318, 452)])
store("t2", (185, 205), 45.7,
      face=[(150, -150), (120, -60), (88, 0), (55, 55), (40, 82), (52, 104), (80, 114), (92, 126), (66, 150), (36, 172)],
      chin=[(34, 285), (72, 292), (76, 318), (64, 360), (64, 400), (78, 440), (108, 470), (150, 492), (215, 526), (300, 556)],
      neck=[(345, 575), (362, 640), (352, 730), (340, 820)],
      nasal=[(78, 98), (110, 104), (180, 108), (260, 110), (330, 118), (400, 126), (450, 140), (490, 168), (508, 205),
             (520, 180), (500, 110), (478, 82), (420, 50), (340, 20), (240, 10), (150, 28), (100, 62)],
      velum_top=[(330, 122), (400, 130), (450, 145), (488, 175), (506, 215)],
      trachea=[(505, 540), (540, 660), (585, 760), (640, 740), (590, 610), (550, 535)])
