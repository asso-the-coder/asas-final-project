"""Video with sound of one saved viewer page: head, tube, spectrum and spectrogram.

Usage: python scripts/make_video.py page.html out.mp4
"""
import base64
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

from make_comparison import BLUE, GRAY, INK, ORANGE, draw_head, frame_at, image, plt, read_page


def main(page, out, fps=25):
    d = read_page(page)
    S, spec, held = d["speaker"], np.asarray(image(d["spec"])), d["frames"][0]
    freqs = np.array(S["freqs"]) / 1000
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "a.wav").write_bytes(base64.b64decode(d["audio"].split(",")[1]))
        for i, now in enumerate(np.arange(0, d["dur"], 1 / fps)):
            fig.clf()
            fr = frame_at(d, now); held = fr or held
            a, b = fig.add_axes([0.02, 0.29, 0.47, 0.61]), fig.add_axes([0.57, 0.68, 0.40, 0.22])
            c, e = fig.add_axes([0.57, 0.36, 0.40, 0.22]), fig.add_axes([0.06, 0.08, 0.92, 0.15])
            draw_head(a, S, held)
            x, r = np.r_[0, np.cumsum(held["len"])], np.sqrt(np.array(held["area"]) / np.pi)
            b.stairs(r, x, baseline=-r, fill=True, color=BLUE, alpha=0.35 if fr is None else 0.8)
            b.set(xlim=(0, 23), ylim=(-2.2, 2.2), xlabel="cm from the vocal folds", yticks=[]); b.spines["left"].set_visible(False)
            H = np.array(held["H"]); c.plot(freqs, H - H.max(), color=ORANGE, lw=2)
            c.set(xlim=(0, 5), ylim=(-60, 5), xlabel="kHz", ylabel="dB"); c.grid(axis="y", color="#e9ebee")
            fig.text(0.02, 0.95, d["title"], fontsize=17)
            fig.text(0.255, 0.25, f"voice {fr['f0']:.0f} Hz" if fr else "no steady pitch: last shape held, not estimated", ha="center", color=GRAY)
            fig.text(0.57, 0.915, "Tube from vocal folds to lips"); fig.text(0.57, 0.595, "Resonances of the simulated tract")
            e.imshow(spec, extent=(0, d["dur"], 0, 5), aspect="auto"); e.axvline(now, color=INK, lw=1.6); e.set(xlabel="Time (s)", ylabel="kHz")
            fig.savefig(tmp / f"{i:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.png"), "-i", str(tmp / "a.wav"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
