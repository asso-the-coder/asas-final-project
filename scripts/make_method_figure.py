"""Slide figure: how the simulator gets from one moment of sound to a vocal tract.

Usage: python scripts/make_method_figure.py    (writes results/figures/slide_sound_to_shape.png)
"""
import numpy as np

import make_comparison as mc
from asas.simulator import inversion, scene
from asas.simulator.anatomy import Speaker

d = mc.read_page(mc.ROOT / "results/simulator/1_Overtone_with_MRI.html")
S, fr = d["speaker"], mc.frame_at(d, 8.0)
sp = Speaker.load("t2", 1.0)
shapes, _ = inversion.codebook(sp)
print(len(shapes), "shapes in the library")
some = scene.frames(sp, shapes[np.random.default_rng(3).choice(len(shapes), 40, replace=False)], np.full(40, 1900.0))

CREAM = "#f1e5c4"                       # background of the slides
mc.plt.rcParams.update({"axes.facecolor": CREAM, "xtick.color": mc.INK, "ytick.color": mc.INK, "axes.labelcolor": mc.INK, "axes.edgecolor": mc.INK})
fig = mc.plt.figure(figsize=(13.8, 4.6), facecolor=CREAM)
ax = [fig.add_axes(b) for b in ([0.065, 0.16, 0.27, 0.70], [0.375, 0.02, 0.28, 0.84], [0.70, 0.02, 0.29, 0.84])]
y = np.array(fr["y"]); f = fr["f0"] * np.arange(1, len(y) + 1) / 1000; y = y - y.max()
k = f < 4.5
ax[0].vlines(f[k], -60, y[k], color="#1a62ad", lw=2.5); ax[0].plot(f[k], y[k], "o", color="#1a62ad", ms=6)
ax[0].set(xlim=(0, 4.6), ylim=(-60, 4)); ax[0].set_xlabel("frequency (kHz)", fontsize=17); ax[0].set_ylabel("level (dB)", fontsize=17)
ax[0].tick_params(labelsize=15)
for q in some:
    ax[1].plot(*np.array(q["tongue"]).T, color="#c65312", lw=1.4, alpha=0.4)
W = np.array(S["wall"])
ax[1].plot(*W.T, color=mc.INK, lw=3); ax[1].set_aspect("equal"); ax[1].axis("off")
ax[1].text(W[:, 0].mean() - 1.5, W[:, 1].max() + 0.5, "palate and throat wall", ha="center", fontsize=15)
ax[1].text(W[:, 0].min() + 2.5, W[:, 1].min() + 1.5, "possible\ntongues", ha="center", fontsize=15, color="#a8430c")
mc.draw_head(ax[2], S, fr)
for x, s in zip((0.2, 0.515, 0.845), ("1. Measure the harmonics", "2. Try 39,000 mouth shapes", "3. Keep the best fit")):
    fig.text(x, 0.92, s, fontsize=20, ha="center")
fig.savefig(mc.OUT / "slide_sound_to_shape.png", dpi=150, facecolor=CREAM)
