"""Figures and a video that compare the estimated tract with the MRI, from a saved viewer page.

Usage: python scripts/make_comparison.py results/simulator/1_Overtone_with_MRI.html
Writes results/figures/simulator_vs_mri.png, simulator_uvula.png and simulator_vs_mri.mp4.
"""
import base64
import io
import json
import pathlib
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
BLUE, ORANGE, INK, GRAY = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 12, "text.color": INK, "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": "#d9dce1", "axes.spines.top": False,
                     "axes.spines.right": False})


def read_page(path):
    s = pathlib.Path(path).read_text(encoding="utf-8")
    return json.loads(s.split('type="application/json">')[1].split("</script>")[0])["data"]


def image(uri):
    return Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1])))


def frame_at(d, t):
    i = int(np.clip(round((t - d["t0"]) / d["hop"]), 0, len(d["index"]) - 1))
    return None if d["index"][i] < 0 else d["frames"][d["index"][i]]


def soft(p, closed=True):
    """Round the corners of a hand-traced outline."""
    p = np.asarray(p, float)
    for _ in range(3):
        q = np.roll(p, -1, 0) if closed else p[1:]
        a = p if closed else p[:-1]
        mid = np.stack([0.75 * a + 0.25 * q, 0.25 * a + 0.75 * q], 1).reshape(-1, 2)
        p = mid if closed else np.vstack([p[:1], mid, p[-1:]])
    return p


def draw_head(ax, S, fr):
    """Cutaway of the head with the estimated airway, colored by sound pressure."""
    W, tg = np.array(S["wall"]), np.array(fr["tongue"])
    O, N, g = np.array(S["rays_o"]), np.array(S["rays_n"]), np.maximum(fr["gap"], 0)[:, None]
    E, press = O + N * g * 1.03, np.array(fr["press"])
    ul, ll, cmap = np.array(fr["ul"]), np.array(fr["ll"]), matplotlib.colormaps["Blues"]
    face, nasal = np.array(S["profile"]["face"]), np.array(S["profile"]["nasal"])
    add = lambda p, **k: ax.add_patch(Polygon(p, closed=True, **k))
    x0, x1, y0, y1 = min(face[:, 0].min(), ul[:, 0].min()) - 0.6, W[:, 0].max() + 2.2, W[0, 1] - 1.6, nasal[:, 1].max() + 0.9
    jaw = [[ll[2, 0], ll[2, 1]], [ll[2, 0] + 0.5, ll[2, 1] - 2.6], [ll[2, 0] + 2.8, ll[2, 1] - 4.4], [tg[0, 0] - 1.6, tg[0, 1] - 0.2], [tg[0, 0] - 1.5, y0 - 1]]
    add(np.vstack([soft(np.vstack([face[:-1], ul[2]]), False), soft(jaw, False), [[x1 + 1, y0 - 1], [x1 + 1, y1 + 1], [face[0, 0], y1 + 1]]]), fc="#e9d3c6", ec="#b99785")
    add(soft(nasal), fc="#edf4fd", ec="#b99785")
    add(np.vstack([W, ul, ll[::-1], tg[::-1]]), fc=cmap(0.15 + 0.8 * press[-1]), ec="none")
    col = lambda v: cmap(0.12 + 0.8 * v)
    n = fr["front"]
    low = np.vstack([W[W[:, 1] <= O[0, 1]], O[:1]]); front = np.vstack([tg[:n], E[:1]])
    cutp = lambda a, t: np.stack([np.interp(t * (len(a) - 1), range(len(a)), a[:, k]) for k in (0, 1)])
    for i in range(12):
        c = col(press[round(i / 12 * 5)]); add([cutp(low, i / 12), cutp(low, (i + 1) / 12), cutp(front, (i + 1) / 12), cutp(front, i / 12)], fc=c, ec=c, lw=0.8)
    for i in range(len(O) - 1):
        c = col(press[5 + i]); add([O[i], O[i + 1], E[i + 1], E[i]], fc=c, ec=c, lw=0.8)
    root = tg[n - 1: -2]
    add(np.vstack([root, soft([root[-1], root[-1] + [0.4, -2.0], root[0] + [-2.6, -1.2], root[0]], False)]), fc="#d98d86", ec="none")
    ax.plot(*root.T, color=ORANGE, lw=2.6)
    v0, v1 = (np.argmin(np.hypot(*(W - p).T)) for p in S["velum"])
    add(np.vstack([W[v1: v0 + 1], np.array(S["profile"]["velum_top"])]), fc="#d98d86", ec="#a4524c")
    top = np.array([p for p in S["profile"]["nasal"][2:6] if p[0] < W[v0, 0] + 0.3])
    top = top[np.argsort(top[:, 0])]                         # from the teeth back to the soft palate
    add(np.vstack([W[v0:-2], top]), fc="#f7f1e3", ec="#b99785")
    for p, s in ((W[-1], 1), (tg[-1], -1)):
        add([[p[0] + .12, p[1]], [p[0] - .12, p[1]], [p[0] - .22, p[1] + s * .9], [p[0] + .3, p[1] + s * .8]], fc="white", ec=GRAY)
    ax.plot(*np.array([tg[0], W[0]]).T, color="white", lw=5, solid_capstyle="round")
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal"); ax.axis("off")


def draw_mri(ax, d, i, fr):
    m, S = d["mri"], d["speaker"]
    ax.imshow(image(m["images"][i]), cmap="gray"); ax.axis("off")
    c, s = np.cos(m["angle"]), np.sin(m["angle"])

    def put(p):
        x, y = np.array(p, float).T * m["k"]; y = -y
        return c * x - s * y + m["ox"], s * x + c * y + m["oy"]
    O, N = np.array(S["rays_o"]), np.array(S["rays_n"])
    g = np.array([np.nan if v is None else v for v in m["gap"][i]], float); g[m["last_ray"]:] = np.nan
    ax.plot(*put(S["wall"]), ls=(0, (3, 3)), color="white", lw=1, alpha=0.8)
    ax.plot(*put(O + N * g[:, None]), color="#4aa3ff", lw=2.6)
    if fr:
        ax.plot(*put(fr["tongue"][fr["front"] - 1: fr["tip"] + 1]), color="#ff8a4c", lw=2.6)
    ax.set(xlim=(0, m["w"]), ylim=(m["h"], 0))


def uvula(d, a=15, b=24):
    """(time, whistle, MRI gap, estimated gap, its sd) at the uvula per image, in mm."""
    rows, m = [], d["mri"]
    for i, (t0, t1) in enumerate(m["span"]):
        f = [q for q in (frame_at(d, t) for t in np.arange(t0 + 0.02, t1, d["hop"])) if q]
        g = np.array([np.nan if v is None else v for v in m["gap"][i]], float)[a:b]
        if i < 10 or len(f) < 2 or not np.isfinite(g).any():     # the first images are too bright to trace
            continue
        rows.append([(t0 + t1) / 2, np.median([q["focus"] for q in f]), 10 * np.nanmean(g),
                     10 * np.mean([np.maximum(q["gap"], 0)[a:b] for q in f]), 10 * np.mean([np.array(q["sd"])[a:b] for q in f]), i])
    return np.array(rows).T


def main(page):
    d = read_page(page); OUT.mkdir(parents=True, exist_ok=True)
    t, whistle, true, est, sd, im = uvula(d)
    # three notes, picked as the most typical image of each pitch range (not by how well they fit)
    fig, ax = plt.subplots(2, 3, figsize=(12.5, 8.6), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for a, (lo, hi) in zip(ax.T, ((1200, 1350), (1550, 1700), (1850, 2050))):
        k = np.flatnonzero((whistle > lo) & (whistle < hi)); k = k[np.argmin(np.abs(true[k] - np.median(true[k])))]
        fr = frame_at(d, t[k])
        draw_head(a[0], d["speaker"], fr); draw_mri(a[1], d, int(im[k]), fr)
        a[0].set_title(f"Whistle at {whistle[k]:.0f} Hz", fontsize=15)
    fig.text(0.5, 0.062, "Top: tract estimated from the sound of this take. Bottom: MRI of the same moment.\nThe singer's head and usual posture were learned from a different take.", ha="center", color=GRAY)
    fig.text(0.40, 0.022, "tongue from sound", color=ORANGE, ha="center", weight="bold"); fig.text(0.60, 0.022, "tongue in MRI", color=BLUE, ha="center", weight="bold")
    fig.savefig(OUT / "simulator_vs_mri.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.7], hspace=0.15))
    ax[0].step(t, whistle, where="mid", color=INK, lw=1.8); ax[0].set_ylabel("Whistle (Hz)")
    ax[1].fill_between(t, est - sd, est + sd, color=ORANGE, alpha=0.18, lw=0)
    ax[1].plot(t, est, color=ORANGE, lw=2.2, label="from the sound (band: 1 SD)"); ax[1].plot(t, true, color=BLUE, lw=2.2, label="MRI")
    ax[1].set(ylabel="Gap at the uvula (mm)", xlabel="Time (s)", ylim=(0, None)); ax[1].legend(frameon=False, ncols=2, loc="lower left")
    r = np.corrcoef(true, est)[0, 1]
    ax[0].set_title(f"The back of the tongue opens and closes with the melody (correlation {r:.2f})", loc="left", fontsize=14)
    for a in ax:
        a.grid(axis="y", color="#e9ebee"); a.set_axisbelow(True)
    fig.savefig(OUT / "simulator_uvula.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("uvula correlation %.2f" % r)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp); fps = 12.5
        (tmp / "a.wav").write_bytes(base64.b64decode(d["audio"].split(",")[1]))
        spec = np.asarray(image(d["spec"]))
        fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
        for i, now in enumerate(np.arange(0, d["dur"], 1 / fps)):
            fig.clf()
            fr = frame_at(d, now); j = next((j for j, s in enumerate(d["mri"]["span"]) if s[0] <= now < s[1]), None)
            a, b, c = fig.add_axes([0.02, 0.28, 0.47, 0.64]), fig.add_axes([0.50, 0.28, 0.47, 0.64]), fig.add_axes([0.06, 0.08, 0.92, 0.17])
            a.axis("off"); b.axis("off")
            if fr:
                draw_head(a, d["speaker"], fr); fig.text(0.255, 0.265, f"voice {fr['f0']:.0f} Hz, strongest overtone {fr['focus']} Hz", ha="center", color=GRAY)
            if j is not None:
                draw_mri(b, d, j, fr)
            fig.text(0.255, 0.945, "Estimated from the sound", ha="center", fontsize=17); fig.text(0.735, 0.945, "MRI at the same moment", ha="center", fontsize=17)
            fig.text(0.68, 0.265, "from sound", ha="center", color=ORANGE, weight="bold"); fig.text(0.79, 0.265, "MRI", ha="center", color=BLUE, weight="bold")
            c.imshow(spec, extent=(0, d["dur"], 0, 5), aspect="auto"); c.axvline(now, color=INK, lw=1.6); c.set(xlabel="Time (s)", ylabel="kHz")
            fig.savefig(tmp / f"{i:04d}.png")
        plt.close(fig)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%04d.png"), "-i", str(tmp / "a.wav"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart",
                        str(OUT / "simulator_vs_mri.mp4")], check=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results/simulator/1_Overtone_with_MRI.html")
