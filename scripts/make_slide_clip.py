"""Silent, looping GIF for the slides: 15 s of the estimated tract next to the MRI.

Usage: python scripts/make_slide_clip.py    (writes results/figures/slide_model_vs_mri.gif and .mp4)
"""
import pathlib
import subprocess
import tempfile

import numpy as np

import make_comparison as mc

CREAM, START, LENGTH, FPS = "#f1e5c4", 6.0, 15.0, 12.5

d = mc.read_page(mc.ROOT / "results/simulator/1_Overtone_with_MRI.html")
spec = np.asarray(mc.image(d["spec"]))
fig = mc.plt.figure(figsize=(10.8, 6.5), dpi=100, facecolor=CREAM)
mc.plt.rcParams.update({"xtick.color": mc.INK, "ytick.color": mc.INK, "axes.labelcolor": mc.INK})
with tempfile.TemporaryDirectory() as tmp:
    tmp = pathlib.Path(tmp)
    for i, now in enumerate(np.arange(START, START + LENGTH - 1e-6, 1 / FPS)):
        fig.clf()
        fr = mc.frame_at(d, now); j = next((j for j, s in enumerate(d["mri"]["span"]) if s[0] <= now < s[1]), None)
        a, b, c = fig.add_axes([0.01, 0.25, 0.48, 0.67]), fig.add_axes([0.51, 0.25, 0.48, 0.67]), fig.add_axes([0.08, 0.10, 0.90, 0.11])
        a.axis("off"); b.axis("off")
        if fr:
            mc.draw_head(a, d["speaker"], fr)
        if j is not None:
            mc.draw_mri(b, d, j, fr)
        fig.text(0.25, 0.94, "Our estimate from sound", ha="center", fontsize=20); fig.text(0.75, 0.94, "Real MRI, same moment", ha="center", fontsize=20)
        c.imshow(spec, extent=(0, d["dur"], 0, 5), aspect="auto"); c.axvline(now, color=mc.INK, lw=2)
        c.set(xlim=(START, START + LENGTH), ylim=(0.5, 2.5), yticks=[1, 2]); c.set_ylabel("kHz", fontsize=14); c.set_xlabel("time (s)", fontsize=14, labelpad=0); c.tick_params(labelsize=13)
        fig.savefig(tmp / f"{i:04d}.png", facecolor=CREAM)
    src, out = ["-framerate", str(FPS), "-i", str(tmp / "%04d.png")], mc.OUT / "slide_model_vs_mri"
    run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *src, *a], check=True)
    run("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", f"{out}.mp4")
    run("-vf", "split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", f"{out}.gif")
