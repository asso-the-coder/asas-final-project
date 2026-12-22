"""Analyze an overtone-singing recording and compare it with the one-tube model.

    .venv/Scripts/python scripts/analyze_recording.py FILE.wav [start_s end_s]

Each 50 ms: drone pitch f0, the strongest harmonic in 1-2.2 kHz, the nearest LPC
formant, and the focus measure eR(1,2) of Bergevin et al. 2020 (share of the spectral
magnitude between 1 and 2 kHz, squared). The most focused moment is fitted with a tube.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, spectrogram

import overtone_model as om
from asas.lpc import lpc

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FS = 10000
CAND = np.arange(80, 300, 0.5)
H = np.arange(1, 16)
FOCUSED = 0.10  # eR threshold, chosen on the Tuvan clips: non-sygyt control T4 stays below 0.07


def analyze(x):
    n, nfft = int(0.12 * FS), 8192
    win, bins = np.hanning(n), nfft / FS
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    order, m = 10, int(0.04 * FS)   # 10 poles = 17 cm tract at 10 kHz
    rows = []
    level = np.sqrt(np.mean(x**2))
    for s in range(0, len(x) - n, int(0.05 * FS)):
        fr = x[s:s + n]
        if np.sqrt(np.mean(fr**2)) < 0.2 * level:
            continue
        S = 20 * np.log10(np.abs(np.fft.rfft(fr * win, nfft)) + 1e-9)
        at = lambda f: S[np.clip(np.round(np.asarray(f) * bins).astype(int), 0, len(S) - 1)]
        # comb score: energy on harmonics minus energy halfway between them
        f0 = CAND[np.argmax((at(np.outer(CAND, H)) - at(np.outer(CAND, H - .5))).mean(1))]
        k = np.arange(1, int(3000 / f0) + 2)
        dB = np.array([S[int((h - .3) * f0 * bins):int((h + .3) * f0 * bins) + 1].max() for h in k])
        band = np.flatnonzero((k * f0 > 1000) & (k * f0 < 2200))
        j = band[dB[band].argmax()]
        prom = dB[j] - max(dB[j - 1], dB[j + 1])
        mag = 10 ** (S / 20)
        eR = (mag[int(1000 * bins):int(2000 * bins)].sum() / mag.sum()) ** 2
        c = s + (n - m) // 2
        r = np.roots(lpc(y[c:c + m] * np.hanning(m), order)[0])
        F = np.angle(r[r.imag > 0.01]) * FS / (2 * np.pi)
        rows.append((s / FS + n / FS / 2, f0, k[j], k[j] * f0, prom,
                     F[np.abs(F - k[j] * f0).argmin()], eR))
    return np.array(rows)


def main():
    path = Path(sys.argv[1])
    x, fs = sf.read(path, always_2d=True)
    x = x.mean(1)
    t0 = float(sys.argv[2]) if len(sys.argv) > 3 else 0.0
    if len(sys.argv) > 3:
        x = x[int(t0 * fs):int(float(sys.argv[3]) * fs)]
    x = resample_poly(x, FS // np.gcd(FS, fs), fs // np.gcd(FS, fs))
    R = analyze(x)
    foc = R[R[:, 6] > FOCUSED]
    print(f"{path.name}: {len(R)} voiced frames, median f0 {np.median(R[:, 1]):.0f} Hz, "
          f"eR median {np.median(R[:, 6]):.2f} max {R[:, 6].max():.2f}, {100 * len(foc) / len(R):.0f}% focused")
    for h in np.unique(foc[:, 2]):
        q = foc[foc[:, 2] == h]
        if len(q) > 2:
            m = np.median(q, axis=0)
            print(f"  harmonic {h:.0f}: {m[3]:.0f} Hz, +{m[4]:.0f} dB, LPC formant {m[5]:.0f} Hz, "
                  f"eR {m[6]:.2f} ({len(q)} frames)")
    if not len(foc):
        print("  no focused overtone found")
        return
    b = foc[foc[:, 6].argmax()]
    T = b[3]
    A = om.area(om.solve(T))
    print(f"  most focused at {t0 + b[0]:.2f} s: {b[2]:.0f} x {b[1]:.0f} = {T:.0f} Hz; "
          f"fitted tube F2/F3 {om.formants(A)[1:3].round()} Hz")

    fg, ax = plt.subplots(1, 3, figsize=(16, 4.6), width_ratios=[1.6, 1.2, 1])
    f, t, S = spectrogram(x, FS, "hann", 1024, 896, 2048)
    SdB = 10 * np.log10(S + 1e-14)
    ax[0].pcolormesh(t + t0, f, SdB, vmin=SdB.max() - 70, vmax=SdB.max(), cmap="magma", rasterized=True)
    ax[0].plot(foc[:, 0] + t0, foc[:, 3], "c.", ms=4, label="focused overtone")
    ax[0].set(ylim=(0, 4000), xlabel="s", ylabel="Hz", title=path.stem)
    ax[0].legend(loc="upper right")
    i = int(b[0] * FS)
    fr = x[max(0, i - 600):i + 600]
    X = 20 * np.log10(np.abs(np.fft.rfft(fr * np.hanning(len(fr)), 8192)) + 1e-9)
    fx = np.fft.rfftfreq(8192, 1 / FS)
    ax[1].plot(fx, X - X.max(), lw=.8, color="#c0504d", label="recording")
    fm = np.arange(50, 4000, 5.0)
    M = 20 * np.log10(np.abs(om.response(A, fm)) / fm)     # same source slope as the model
    ax[1].plot(fm, M - M.max(), color="#1f4e79", label="fitted one-tube model")
    ax[1].set(xlim=(0, 4000), ylim=(-70, 5), xlabel="Hz", ylabel="dB", title=f"{T:.0f} Hz = {b[2]:.0f} x f0")
    ax[1].legend()
    rad = np.sqrt(A / np.pi)
    ax[2].fill_between(om.X, -rad, rad, step="mid", color="#e8a598")
    ax[2].set(xlabel="cm from glottis (lips at right)", ylabel="tube radius (cm)", title="One shape that fits (estimate)")
    fg.tight_layout()
    out = om.ROOT / "results/figures" / f"recording_{path.stem}.png"
    fg.savefig(out, dpi=130)
    print("  figure:", out)


if __name__ == "__main__":
    main()
