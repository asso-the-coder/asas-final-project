"""Singer's formant analysis: figures + audio for the opera part of the talk.

Mirrors the overtone-singing slides: (1) real spectrogram, (2) normal vs
technique tube, (3) one fixed source through a changing tube, (4) limitations.

Run from the repo root:  PYTHONPATH=src python scripts/opera_analysis.py
Needs data/raw/vocalset/m2_*.wav and data/raw/jingju/*.wav (see data/raw/SOURCES.md).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import spectrogram, welch

from asas.lpc import lpc, reflection_to_area
from asas.preprocess import pre_emphasis, resample, to_mono
from asas.tube import formants, glottal_source, harmonic_levels, impulse_response, tube_response

RAW = "data/raw"
FIG = "results/figures"
AUD = "results/audio"
os.makedirs(FIG, exist_ok=True)
os.makedirs(AUD, exist_ok=True)

# Teammate's slide style
REAL_C, MODEL_C, ORANGE, INK = "#A9442E", "#1F5E9C", "#F0A030", "#3B2F2A"
JJ_C, SPEAK_C = "#6B8E23", "#7A7A7A"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.transparent": True, "font.family": "DejaVu Sans"})

numbers = []


def note(s):
    print(s)
    numbers.append(s)


# ---------------------------------------------------------------- recordings
def load(path, t0, t1):
    x, fs = sf.read(os.path.join(RAW, path))
    x = to_mono(x)[int(t0 * fs):int(t1 * fs)]
    return x / np.max(np.abs(x)), fs


OPERA, FS = load("vocalset/m2_long_forte_a.wav", 4.1, 6.1)
SPEAK, _ = load("vocalset/m2_row_spoken.wav", 4.2, 6.7)
JINGJU, _ = load("jingju/lsxp-Wei_guo_jia-Hong_yang_dong-sizhu__teacher.wav", 33.0, 36.5)
DAN, _ = load("jingju/daxp-Jiao_zhang_sheng-Xi_shi-qianmen__teacher.wav", 10.6, 12.4)


def f0_track(x, fs, frame=0.06, hop=0.02, fmin=70, fmax=600):
    n, h = int(frame * fs), int(hop * fs)
    out = []
    for i in range(0, len(x) - n, h):
        s = x[i:i + n] * np.hanning(n)
        r = np.correlate(s, s, "full")[n - 1:]
        lo, hi = int(fs / fmax), int(fs / fmin)
        if r[0] <= 0:
            continue
        lag = lo + np.argmax(r[lo:hi])
        if r[lag] / r[0] > 0.5:
            out.append(fs / lag)
    return np.array(out)


def ltas(x, fs):
    e = np.convolve(x ** 2, np.ones(1024) / 1024, "same")
    f, p = welch(x[e > 0.03 * e.max()], fs, nperseg=4096)
    return f, 10 * np.log10(p / p.max())


def band_contrast(x, fs):
    """Level of the 2-4 kHz band re the 0-2 kHz band (dB): singer's formant strength."""
    f, p = welch(x, fs, nperseg=4096)
    return 10 * np.log10(p[(f >= 2000) & (f < 4000)].sum() / p[f < 2000].sum())


def harmonic_profile(x, fs, f0_hint, fmax=4000.0, frame=0.08):
    """Average harmonic levels (dB, 0 = strongest) over short frames, following vibrato."""
    n = int(frame * fs)
    nfft = 1 << 15
    levels = []
    for i in range(0, len(x) - n, n // 2):
        s = x[i:i + n]
        f0s = f0_track(s, fs, frame=frame * 0.99, hop=frame)
        if len(f0s) == 0 or abs(f0s[0] - f0_hint) > 0.15 * f0_hint:
            continue
        f0 = f0s[0]
        S = np.abs(np.fft.rfft(s * np.hanning(n), nfft))
        fr = np.fft.rfftfreq(nfft, 1 / fs)
        hs = np.arange(1, int(fmax // f0_hint) + 1)
        lv = [S[(fr > (h - 0.3) * f0) & (fr < (h + 0.3) * f0)].max() for h in hs]
        levels.append(20 * np.log10(lv))
    L = np.mean(levels, axis=0)
    return np.arange(1, len(L) + 1) * f0_hint, L - L.max()


f0_opera = float(np.median(f0_track(OPERA, FS)))
f0_speak = float(np.median(f0_track(SPEAK, FS)))
f0_jj = float(np.median(f0_track(JINGJU, FS)))
f0_dan = float(np.median(f0_track(DAN, FS)))
note(f"f0 (median): opera /a/ {f0_opera:.0f} Hz, same singer speaking {f0_speak:.0f} Hz, "
     f"Jingju laosheng {f0_jj:.0f} Hz, Jingju dan {f0_dan:.0f} Hz")
for name, x in [("opera /a/", OPERA), ("speaking", SPEAK), ("Jingju laosheng", JINGJU), ("Jingju dan", DAN)]:
    note(f"2-4 kHz band re 0-2 kHz band, {name}: {band_contrast(x, FS):+.1f} dB")

# ---------------------------------------------------------------- tube shapes
DX = 0.25  # section length, cm


def build(pts, length):
    x = np.arange(DX / 2, length, DX)
    xs, As = zip(*pts)
    return np.interp(x, xs, As)


def oral(off, a_start):
    """Pharyngeal constriction + oral cavity of /a/, starting `off` cm above the glottis."""
    return [(off + 1.0, a_start), (off + 5, 0.6), (off + 7.5, 0.8), (off + 9.5, 4.5),
            (off + 11.5, 8.0), (off + 14, 8.0), (off + 15.5, 5.0)]


EPI_LEN, EPI_A, PHAR_A = 3.0, 0.3, 4.5
# glottis -> lips, cm^2
NORMAL = build([(0, 1.8)] + oral(2.0, 1.8), 17.5)
OPERATIC = build([(0, EPI_A), (EPI_LEN, EPI_A), (EPI_LEN + 0.3, PHAR_A), (EPI_LEN + 1, PHAR_A)]
                 + oral(EPI_LEN + 1, PHAR_A), 19.5)
CONTROL = OPERATIC.copy()
CONTROL[: int(EPI_LEN / DX)] = 1.8  # epilarynx opened to its normal width

note(f"Tubes: normal /a/ 17.5 cm; operatic 19.5 cm (larynx 2 cm lower), epilarynx {EPI_LEN} cm "
     f"at {EPI_A} cm^2 vs lower pharynx {PHAR_A} cm^2 (ratio 1/{PHAR_A / EPI_A:.0f}; Sundberg: < 1/6)")
for name, a in [("normal", NORMAL), ("operatic", OPERATIC), ("control (epilarynx opened)", CONTROL)]:
    note(f"Formants {name}: " + ", ".join(f"{v:.0f}" for v in formants(a, DX)[:5]) + " Hz")


def sf_level(areas, f0):
    """Strongest harmonic in 2.3-3.7 kHz re strongest harmonic overall (dB)."""
    h, L = harmonic_levels(areas, DX, f0)
    L = L - L.max()
    return L[(h > 2300) & (h < 3700)].max()


def peak_height(areas, f0):
    """Teammate's metric: strongest formant peak above the next strongest (on the harmonic comb)."""
    h, L = harmonic_levels(areas, DX, f0)
    pk = [L[i] for i in range(1, len(L) - 1) if L[i] > L[i - 1] and L[i] > L[i + 1]]
    pk = sorted(pk, reverse=True)
    return pk[0] - pk[1] if len(pk) > 1 else np.nan


for name, a in [("normal", NORMAL), ("operatic", OPERATIC), ("control", CONTROL)]:
    note(f"Model, f0={f0_opera:.0f} Hz, {name}: singer's formant (2.3-3.7 kHz) at "
         f"{sf_level(a, f0_opera):+.1f} dB re strongest harmonic")
note(f"[each tube re its OWN strongest harmonic] Operatic tube raises the 3 kHz region by {sf_level(OPERATIC, f0_opera) - sf_level(NORMAL, f0_opera):.1f} dB "
     f"vs normal /a/; opening only the epilarynx (control) drops it by "
     f"{sf_level(OPERATIC, f0_opera) - sf_level(CONTROL, f0_opera):.1f} dB")

hr, Lr = harmonic_profile(OPERA, FS, f0_opera)
real_sf = Lr[(hr > 2300) & (hr < 3700)].max()
note(f"Real singer (m2 forte /a/): strongest harmonic in 2.3-3.7 kHz at {real_sf:+.1f} dB re strongest")
band_r = (hr > 2300) & (hr < 3700)
REAL_PK = hr[band_r][np.argmax(Lr[band_r])] / 1000  # kHz
hm_, Lm_ = harmonic_levels(OPERATIC, DX, f0_opera)
band_m = (hm_ > 2300) & (hm_ < 3700)
MODEL_PK = hm_[band_m][np.argmax(Lm_[band_m])] / 1000
note(f"Singer's formant peak: real {REAL_PK*1000:.0f} Hz, model {MODEL_PK*1000:.0f} Hz (harmonic nearest the peak)")

# ---------------------------------------------------------------- Fig 1: spectrogram
def spec(x, fs):
    f, t, S = spectrogram(x, fs, nperseg=2048, noverlap=2048 - 256)
    return f, t, 10 * np.log10(S + 1e-12)


def norm_db(S):
    return S - np.percentile(S, 99.7)


gap = np.zeros(int(0.25 * FS))
segs = [("speaking", SPEAK), ("opera /a/", OPERA), ("Jingju (laosheng)", JINGJU)]
cat = np.concatenate([np.concatenate([s, gap]) for _, s in segs])
f, t, S = spec(cat, FS)
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.pcolormesh(t, f / 1000, norm_db(S), vmin=-60, vmax=0, cmap="inferno", shading="auto")
ax.set_ylim(0, 4)
ax.set_ylabel("frequency (kHz)")
ax.set_xlabel("time (s)")
t0 = 0
for name, s in segs:
    d = len(s) / FS
    ax.text(t0 + d / 2, 3.78, name, color="white", ha="center", va="top", fontsize=16, fontweight="bold")
    t0 += d + len(gap) / FS
    ax.axvline(t0 - len(gap) / FS / 2, color="white", lw=2)
o0 = len(SPEAK) / FS + len(gap) / FS
od = len(OPERA) / FS
ax.annotate(f"singer's formant\n≈ {REAL_PK:.1f} kHz", xy=(o0 + od / 2, REAL_PK - 0.08), xytext=(o0 + od / 2, 1.55),
            color="white", fontsize=15, fontweight="bold", ha="center", va="center",
            arrowprops=dict(color="white", arrowstyle="->", lw=2.5))
j0 = o0 + len(OPERA) / FS + len(gap) / FS
ax.text(j0 + 1.75, 2.05, "weaker 3 kHz band;\nenergy stays below 1.2 kHz", color="white", ha="center",
        fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(f"{FIG}/opera_1_spectrogram.png", dpi=200)
plt.close(fig)

# Fig 1b: long-term average spectra
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.axvspan(2.3, 3.7, color=ORANGE, alpha=0.25, lw=0)
for name, x, c in [("speaking", SPEAK, SPEAK_C), ("Jingju laosheng", JINGJU, JJ_C), ("opera /a/", OPERA, REAL_C)]:
    fr, P = ltas(x, FS)
    k = np.ones(9) / 9
    ax.plot(fr / 1000, np.convolve(P, k, "same"), color=c, lw=2.2, label=name)
ax.text(3.0, 1, "singer's\nformant region", ha="center", va="top", fontsize=13, color=INK)
ax.set_xlim(0, 4.5)
ax.set_ylim(-60, 3)
ax.set_xlabel("frequency (kHz)")
ax.set_ylabel("level (dB)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=14)
fig.tight_layout()
fig.savefig(f"{FIG}/opera_1b_ltas.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: tubes
def draw_tube(ax, areas, title, labels=()):
    r = np.sqrt(areas / np.pi)
    x_lips = np.arange(len(areas))[::-1] * DX  # distance from lips; glottis at the right
    xs = np.repeat(np.r_[x_lips + DX, x_lips[-1]][::-1], 2)[1:-1]
    xs = np.r_[x_lips[-1], np.repeat(x_lips[::-1][1:], 2), x_lips[0] + DX]
    ys = np.repeat(r[::-1], 2)
    ax.fill_between(xs, -ys, ys, color=ORANGE, ec=INK, lw=1.3, step=None)
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold")
    for txt, xy, xyt in labels:
        ax.annotate(txt, xy=xy, xytext=xyt, color="#8B2E1F", fontsize=14, fontweight="bold", ha="center",
                    arrowprops=dict(color="#8B2E1F", arrowstyle="->", lw=1.6))
    ax.set_ylim(-2.2, 2.2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
draw_tube(axs[0], NORMAL, "Normal vowel /a/")
draw_tube(axs[1], OPERATIC, "Operatic /a/",
          labels=[("narrow epilarynx", (18.0, 0.35), (16.0, 1.75)),
                  ("wide lower pharynx", (15.5, -1.25), (12.5, -2.05)),
                  ("larynx 2 cm lower", (19.5, 0.0), (19.0, -2.05))])
axs[0].axvline(17.5, color=INK, ls=":", lw=1)
axs[1].axvline(17.5, color=INK, ls=":", lw=1)
axs[1].set_xlim(-0.3, 20.3)
axs[1].set_xlabel("distance from lips (cm), lips at left, vocal folds at right")
fig.tight_layout()
fig.savefig(f"{FIG}/opera_2_tubes.png", dpi=200)
plt.close(fig)

# Fig 2b: LPC (Levinson-Durbin) areas from the real recordings, order 10 at 10 kHz
def lpc_areas(x, fs, order=10, fs_lpc=10000, frame=0.03):
    y = pre_emphasis(resample(x, fs, fs_lpc))
    n = int(frame * fs_lpc)
    A = []
    for i in range(0, len(y) - n, n // 2):
        s = y[i:i + n] * np.hamming(n)
        if np.sum(s ** 2) < 1e-3 * n * np.var(y):
            continue
        _, k, _ = lpc(s, order)
        a = reflection_to_area(k)
        A.append(np.log(a / a.mean()))
    return np.exp(np.median(A, axis=0))  # lips (index 0) -> glottis


A_op = lpc_areas(OPERA, FS)
fig, ax = plt.subplots(figsize=(9, 3.6))
for name, A, c in [("opera /a/ (real)", A_op, REAL_C)]:
    r = np.sqrt(A / A.max())
    xs = np.arange(len(r) + 1) * 1.75
    ax.stairs(r, xs, baseline=-r, fill=True, color=ORANGE, ec=INK, lw=1.3, label=name)
ax.set_yticks([])
ax.set_ylim(-1.1, 1.1)
ax.spines["left"].set_visible(False)
ax.set_xlabel("distance from lips (cm), 11 sections of 1.75 cm")
ax.set_title("Levinson-Durbin estimate from the recording (order 10)", loc="left", fontsize=15)
fig.tight_layout()
fig.savefig(f"{FIG}/opera_2b_lpc_area.png", dpi=200)
plt.close(fig)
note("LPC relative areas, opera /a/ (lips -> glottis): " + ", ".join(f"{v:.2f}" for v in A_op / A_op.max()))

# ---------------------------------------------------------------- synthesis
def rosenberg_train(f0, dur, fs, vib_rate=0.0, vib_depth=0.0, open_q=0.6, speed=2.0):
    """Glottal-flow pulse train (Rosenberg-type pulses), optional vibrato."""
    t = np.arange(int(dur * fs)) / fs
    inst = f0 * (1 + vib_depth * np.sin(2 * np.pi * vib_rate * t))
    phase = np.cumsum(inst) / fs % 1.0
    tp = open_q * speed / (1 + speed)
    tn = open_q - tp
    g = np.where(phase < tp, 0.5 * (1 - np.cos(np.pi * phase / tp)),
                 np.where(phase < open_q, np.cos(np.pi / 2 * (phase - tp) / tn), 0.0))
    return g - g.mean()


def synth(areas, f0, dur, fs=FS, vib=True):
    src = rosenberg_train(f0, dur, fs, vib_rate=5.5 if vib else 0, vib_depth=0.02 if vib else 0)
    h = impulse_response(areas, DX, fs)
    y = np.convolve(src, h)[: len(src)]
    return y / np.max(np.abs(y))


def fade(y, fs=FS, ms=20):
    n = int(ms / 1000 * fs)
    w = np.ones(len(y))
    w[:n] = np.linspace(0, 1, n)
    w[-n:] = np.linspace(1, 0, n)
    return y * w


# ---------------------------------------------------------------- Fig 3: spectrogram of the A/B demo
# Same order as opera_ab_demo.mp3: model normal tube -> model operatic tube -> real singer.
SEG = 1.6
GAP = np.zeros(int(0.5 * FS))
DEMO_PARTS = [fade(0.89 * s / np.max(np.abs(s))) for s in
              (synth(NORMAL, f0_opera, SEG), synth(OPERATIC, f0_opera, SEG), OPERA[: int(2.0 * FS)])]
DEMO = np.concatenate([DEMO_PARTS[0], GAP, DEMO_PARTS[1], GAP, DEMO_PARTS[2]])

fig, ax = plt.subplots(figsize=(14, 4.8))
f, t, S = spec(DEMO, FS)
# 40 dB range (not 60) so the 13 dB normal-vs-operatic difference is visible
ax.pcolormesh(t, f / 1000, norm_db(S), vmin=-40, vmax=0, cmap="inferno", shading="auto")
ax.set_ylim(0, 4)
ax.set_ylabel("frequency (kHz)")
ax.set_xlabel("time (s)")
starts, t0 = [], 0.0
for part in DEMO_PARTS:
    starts.append(t0)
    t0 += len(part) / FS + len(GAP) / FS
mids = [s0 + len(p) / FS / 2 for s0, p in zip(starts, DEMO_PARTS)]
titles = ["① model: normal tube", "② model: operatic tube", "③ real singer"]
for m, ttl in zip(mids, titles):
    ax.text(m, 3.85, ttl, color="white", ha="center", va="top", fontsize=15, fontweight="bold")
for s0, p in zip(starts[1:], DEMO_PARTS[:-1]):
    ax.axvline(s0 - len(GAP) / FS / 2, color="white", lw=2)
ax.annotate(f"weak at\n\u2248 {MODEL_PK:.1f} kHz", xy=(mids[0], MODEL_PK - 0.08), xytext=(mids[0], 1.55), color="white",
            fontsize=15, fontweight="bold", ha="center", va="center",
            arrowprops=dict(color="white", arrowstyle="->", lw=2.5))
for m, pk in [(mids[1], MODEL_PK), (mids[2], REAL_PK)]:
    ax.annotate(f"singer's formant\n≈ {pk:.1f} kHz", xy=(m, pk - 0.08), xytext=(m, 1.55), color="white",
                fontsize=15, fontweight="bold", ha="center", va="center",
                arrowprops=dict(color="white", arrowstyle="->", lw=2.5))
fig.tight_layout()
fig.savefig(f"{FIG}/opera_3_synthesis.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig 3b: the +13 dB and the control, as numbers
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axvspan(2.3, 3.7, color=ORANGE, alpha=0.25, lw=0)
styles = [("normal tube", NORMAL, "#7A7A7A", "--"), ("operatic tube", OPERATIC, MODEL_C, "-"),
          ("operatic, epilarynx widened", CONTROL, REAL_C, ":")]
ref = None
lv = {}
for name, a, c, ls in styles:
    h, L = harmonic_levels(a, DX, f0_opera)
    if ref is None:
        ref = L.max()  # 0 dB = strongest harmonic of the normal tube, same for all three
    L = L - ref
    ax.plot(h / 1000, L, ls, marker="o", color=c, lw=2.4, ms=5, label=name)
    lv[name] = L[(h > 2300) & (h < 3700)].max()
x_ann = 3.85
y_n, y_o, y_c = lv["normal tube"], lv["operatic tube"], lv["operatic, epilarynx widened"]
for y in (y_n, y_o, y_c):
    ax.plot([3.55, x_ann + 0.05], [y, y], color=INK, lw=0.8)
ax.annotate("", xy=(x_ann, y_o), xytext=(x_ann, y_n), arrowprops=dict(arrowstyle="->", color=MODEL_C, lw=2.5))
ax.text(x_ann + 0.07, (y_o + y_n) / 2, f"+{y_o - y_n:.0f} dB", color=MODEL_C, fontsize=16, fontweight="bold",
        va="center")
ax.annotate("", xy=(x_ann - 0.12, y_c), xytext=(x_ann - 0.12, y_o), arrowprops=dict(arrowstyle="->", color=REAL_C, lw=2.5))
ax.text(x_ann - 0.2, (y_o + y_c) / 2, f"\u2212{y_o - y_c:.0f} dB", color=REAL_C, fontsize=16, fontweight="bold",
        va="center", ha="right")
ax.text(3.0, 4, "singer's formant", ha="center", fontsize=14)
ax.set_xlim(0, 4.45)
ax.set_ylim(-45, 8)
ax.set_xlabel("frequency (kHz)")
ax.set_ylabel(f"harmonic level (dB), f0 = {f0_opera:.0f} Hz")
ax.legend(frameon=False, loc="lower left", fontsize=13)
fig.tight_layout()
fig.savefig(f"{FIG}/opera_3b_control.png", dpi=200)
plt.close(fig)
note(f"[USE ON SLIDES; same reference for all tubes, Fig 3b] 0 dB = strongest normal-tube harmonic: singer's formant normal {y_n:.1f}, operatic {y_o:.1f}, "
     f"control {y_c:.1f} dB -> +{y_o - y_n:.1f} / -{y_o - y_c:.1f} dB")

# ---------------------------------------------------------------- Fig 4: harmonic levels real vs model
hm, Lm = harmonic_levels(OPERATIC, DX, f0_opera)
Lm = Lm - Lm.max()
n = min(len(hm), len(hr))
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(hr[:n] / 1000, Lr[:n], "o-", color=REAL_C, lw=2.2, ms=6)
ax.plot(hm[:n] / 1000, Lm[:n], "o-", color=MODEL_C, lw=2.2, ms=6)
ax.axvspan(2.3, 3.7, color=ORANGE, alpha=0.25, lw=0)
ax.text(3.0, 3, "singer's formant", ha="center", fontsize=14)
ax.set_xlim(0, 4.05)
ax.set_ylim(-65, 8)
ax.set_xlabel("frequency (kHz)")
ax.set_ylabel(f"harmonic level (dB), f0 = {f0_opera:.0f} Hz")
ax.text(0.05, 0.08, "our model", color=MODEL_C, fontsize=17, fontweight="bold", transform=ax.transAxes)
ax.text(0.05, 0.18, "real singer", color=REAL_C, fontsize=17, fontweight="bold", transform=ax.transAxes)
fig.tight_layout()
fig.savefig(f"{FIG}/opera_4_limits.png", dpi=200)
plt.close(fig)
rms = np.sqrt(np.mean((Lr[:n] - Lm[:n]) ** 2))
note(f"Real vs model harmonic levels (0-4 kHz): RMS difference {rms:.1f} dB; "
     f"model F1 region {Lm[:4].max():+.1f}, real {Lr[:4].max():+.1f}; "
     f"model 2.3-3.7 kHz {Lm[(hm[:n] > 2300) & (hm[:n] < 3700)].max():+.1f} dB, real {real_sf:+.1f} dB")

# ---------------------------------------------------------------- audio
def write(name, y):
    y = fade(0.89 * y / np.max(np.abs(y)))
    sf.write(f"{AUD}/{name}.wav", y, FS)
    sf.write(f"{AUD}/{name}.mp3", y, FS, format="MP3")


write("opera_real_operatic", OPERA)
write("opera_real_spoken", SPEAK)
write("jingju_real_laosheng", JINGJU)
write("jingju_real_dan", DAN)
write("opera_model_normal", synth(NORMAL, f0_opera, 2.0))
write("opera_model_operatic", synth(OPERATIC, f0_opera, 2.0))
write("opera_model_control", synth(CONTROL, f0_opera, 2.0))
write("opera_ab_demo", DEMO)  # identical to what Fig 3 shows

with open("results/opera_numbers.txt", "w") as fh:
    fh.write("\n".join(numbers) + "\n")
print("done")
