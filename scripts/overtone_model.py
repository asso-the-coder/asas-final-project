"""Can ONE tube + ONE source produce overtone singing (sygyt)?

Forward model: 1-D tube (area function, glottis -> lips), lossy transmission line,
one harmonic glottal source. Constriction positions and target frequencies follow
Bergevin et al. 2020 (eLife 9:e50476): f0 = 150 Hz, ~0.09 cm^2 constriction at
12.5-13.5 cm, moderate constriction near 5 cm, expansion at 7-10.5 cm.
The area functions are OUR reconstruction, not the published MRI data.

Run:  .venv/Scripts/python scripts/overtone_model.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asas.lpc import lpc, reflection_to_area  # noqa: E402

RHO, C = 1.14e-3, 35000.0          # air density g/cm^3, speed of sound cm/s
L, NSEC = 17.0, 68                 # tract length cm, 0.25 cm sections
DX = L / NSEC
X = (np.arange(NSEC) + 0.5) * DX   # section centers, cm from the glottis
F0 = 150.0
KNOTS = np.array([0, 2, 5, 7, 9, 10.5, 12, 13, 14, 15.5, 17])
BASE = np.array([.5, 1.5, 1.5, 2.5, 3.0, 2.5, 1.2, .8, 1.5, 2.0, 1.5])
FOCUS = np.array([.5, 1.8, .9, 3.5, 4.5, 3.0, .5, .09, 1.5, 2.5, 1.0])


def area(knots):
    return np.exp(PchipInterpolator(KNOTS, np.log(knots))(X))


def response(A, f, lossy=True):
    """Lip/glottis volume-velocity ratio U_lips/U_glottis."""
    w = 2 * np.pi * np.maximum(np.asarray(f, float), 1.0)
    rl = np.sqrt(A[-1] / np.pi)
    P = 1j * w * RHO * 8 * rl / (3 * np.pi * A[-1])       # radiation reactance
    if lossy:
        P = P + RHO * w**2 / (2 * np.pi * C)              # radiation resistance
    U = np.ones_like(P)
    for a in A[::-1]:
        S = 2 * np.sqrt(np.pi * a)
        z, y = 1j * w * RHO / a, 1j * w * a / (RHO * C**2)
        if lossy:                                         # viscosity, heat, walls
            z = z + S / a**2 * np.sqrt(w * RHO * 1.86e-4 / 2)
            y = y + S * 0.4 / (RHO * C**2) * np.sqrt(5.5e-5 * w / (2 * 0.24 * RHO))
            y = y + S / (1600 + 1j * w * 1.5)
        g, zc = np.sqrt(z * y), np.sqrt(z / y)
        ch, sh = np.cosh(g * DX), np.sinh(g * DX)
        P, U = ch * P + zc * sh * U, sh / zc * P + ch * U
    return 1 / U


GRID = np.arange(100.0, 5000.0, 20.0)


def formants(A, n=4):
    """Lossless resonances (zeros of 1/H); these stay separable when merging."""
    d = (1 / response(A, GRID, lossy=False)).real
    i = np.flatnonzero(d[:-1] * d[1:] < 0)[:n]
    F = GRID[i] + 20 * d[i] / (d[i] - d[i + 1])
    return np.pad(F, (0, n - len(F)), constant_values=5000.0)


def solve(target, half_gap=40.0):
    """Move F2 and F3 onto `target`, staying close to the FOCUS shape."""
    def cost(p):
        F = formants(area(np.exp(p)))
        return np.r_[(F[1] - target + half_gap) / 10, (F[2] - target - half_gap) / 10,
                     0.5 * (p - np.log(FOCUS))]
    r = least_squares(cost, np.log(FOCUS), diff_step=1e-3,
                      bounds=(np.log(.05), np.log(8)))
    return np.exp(r.x)


def harmonics(A, fs, fmax=5000):
    """Amplitudes and phases of k*F0 at the microphone, one glottal source."""
    f = np.arange(F0, min(fmax, fs / 2), F0)
    return f, response(A, f) * (F0 / f) ** 2 * 1j * f / F0   # -12 dB/oct source, +6 radiation


def synth(shapes, dur, fs=44100):
    """Additive synthesis, gliding between successive area functions."""
    n = int(dur * fs)
    t = np.arange(n) / fs
    seg = np.linspace(0, dur, len(shapes) * 2)            # hold, glide, hold, ...
    H = np.repeat([harmonics(A, fs)[1] for A in shapes], 2, axis=0)
    f = harmonics(shapes[0], fs)[0]
    x = sum(np.interp(t, seg, np.abs(H[:, k])) * np.cos(2 * np.pi * fk * t + np.angle(H[0, k]))
            for k, fk in enumerate(f))
    ramp = np.minimum(1, np.minimum(t, dur - t) / 0.03)
    return 0.8 * x * ramp / np.max(np.abs(x))


def stats(A, target):
    """Level of the target harmonic over its louder neighbor, and energy share in 1-2 kHz."""
    f, H = harmonics(A, 44100)
    dB = 20 * np.log10(np.abs(H))
    k = int(round(target / F0)) - 1
    band = (f >= 1000) & (f <= 2000)
    return dB[k] - max(dB[k - 1], dB[k + 1]), np.sum(np.abs(H[band])**2) / np.sum(np.abs(H)**2)


def lpc_inverse(x, fs_in, fs=10000):
    """Course method: LPC -> formants, and reflection coefficients -> areas.

    Areas are returned glottis -> lips for both textbook conventions: loss at the
    glottis (Wakita: -k, listed from the lips) and loss at the lips (+k, listed
    from the glottis).
    """
    y = resample_poly(x, fs, fs_in)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    m, n, order = len(y) // 2, int(0.03 * fs), int(round(2 * L * fs / C))
    a, k, _ = lpc(y[m:m + n] * np.hanning(n), order)
    r = np.roots(a)
    F = np.sort(np.angle(r[r.imag > 0.01])) * fs / (2 * np.pi)
    return F, {"loss at glottis": reflection_to_area(-k)[:order][::-1],
               "loss at lips": reflection_to_area(k)[:order]}


def main():
    out, fig = ROOT / "results/audio", ROOT / "results/figures"
    targets = [k * F0 for k in range(8, 13)]
    base = area(BASE)
    print("baseline formants", formants(base).round())
    shapes = {}
    for T in targets:
        kn = solve(T)
        shapes[T] = area(kn)
        gain, eR = stats(shapes[T], T)
        b_gain, b_eR = stats(base, T)
        print(f"target {T:.0f} Hz ({T/F0:.0f}f0): F1-4 {formants(shapes[T]).round()} min area "
              f"{shapes[T].min():.2f} at {X[shapes[T].argmin()]:.1f} cm | harmonic over neighbors "
              f"{gain:+.1f} dB (baseline {b_gain:+.1f}) | 1-2 kHz energy {eR:.2f} (baseline {b_eR:.2f})")

    sf.write(out / "1_normal_vowel.wav", synth([base], 2.0), 44100)
    sf.write(out / "2_overtone_1800Hz.wav", synth([shapes[1800.0]], 2.0), 44100)
    sf.write(out / "3_overtone_melody.wav",
             synth([base] + [shapes[k * F0] for k in (8, 9, 10, 12, 10, 9, 8)], 8.0), 44100)

    # Control: same shape, but open the tongue-tip constriction (no separate front cavity)
    opened = shapes[1800.0].copy()
    opened[(X > 11) & (X < 14.5)] = 1.5
    print(f"tongue tip opened: F1-4 {formants(opened).round()}, 12f0 over neighbors "
          f"{stats(opened, 1800)[0]:+.1f} dB")

    inv = {}
    for name, A in (("vowel", base), ("overtone", shapes[1800.0])):
        F, est = lpc_inverse(synth([A], 1.0), 44100)
        print(f"LPC on {name}: formants {F[:4].round()} (model {formants(A).round()})")
        for conv, e in est.items():
            edges = np.linspace(0, L, len(e) + 1)
            true = [A[(X >= a) & (X < b)].mean() for a, b in zip(edges, edges[1:])]
            r = np.corrcoef(np.log(e), np.log(true))[0, 1]
            inv[name, conv] = e, r
            print(f"  shape, {conv}: log-area correlation {r:+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.arange(50, 4500, 5.0)
    fg, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    for col, (name, A, T) in enumerate((("Normal vowel", base, None),
                                        ("Overtone singing (12 f0 = 1800 Hz)", shapes[1800.0], 1800))):
        rad = np.sqrt(A / np.pi)
        ax[0, col].fill_between(X, -rad, rad, step="mid", color="#e8a598")
        ax[0, col].set(title=name, xlabel="cm from glottis (lips at right)", ylabel="tube radius (cm)", ylim=(-1.6, 1.6))
        ax[1, col].plot(f, 20 * np.log10(np.abs(response(A, f))), color="#1f4e79", label="tract filter")
        fh, H = harmonics(A, 44100)
        ax[1, col].vlines(fh[fh < 4500], -60, 20 * np.log10(np.abs(H))[fh < 4500], color="#c0504d", label="output harmonics")
        ax[1, col].set(xlabel="Hz", ylabel="dB", ylim=(-60, 50))
        ax[1, col].legend()
    for T in targets:
        ax[0, 2].plot(X, shapes[T], label=f"{T:.0f} Hz")
        ax[1, 2].plot(f, 20 * np.log10(np.abs(response(shapes[T], f))))
    ax[0, 2].set(title="Shapes for each melody note", xlabel="cm from glottis", ylabel="area (cm²)")
    ax[0, 2].legend()
    ax[1, 2].set(title="Merged F2+F3 moves with the shape", xlabel="Hz", ylabel="dB")
    fg.tight_layout()
    fg.savefig(fig / "overtone_forward_model.png", dpi=130)

    fg, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, (name, A) in zip(ax, (("vowel", base), ("overtone", shapes[1800.0]))):
        a.semilogy(X, A / A.max(), "k", lw=2.5, label="true shape")
        for conv, c in (("loss at glottis", "#c0504d"), ("loss at lips", "#1f4e79")):
            e, r = inv[name, conv]
            a.step((np.arange(len(e)) + .5) * L / len(e), e / e.max(), where="mid", color=c,
                   label=f"LPC, {conv} (r={r:.2f})")
        a.set(title=f"Recovering the shape from sound: {name}", xlabel="cm from glottis", ylabel="relative area")
        a.legend()
    fg.tight_layout()
    fg.savefig(fig / "overtone_lpc_inverse.png", dpi=130)


if __name__ == "__main__":
    main()
