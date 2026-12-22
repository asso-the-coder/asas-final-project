"""Sound from a sequence of vocal tract shapes: every harmonic of the voice, filtered by the tube."""
import numpy as np

from .inversion import source_db


def render(speaker, t, f0, p, fs=16000, tone=None, level=None, alternate=1.0, vibrato=0.0, seed=0):
    """Synthesize frames (times t, pitch f0, settings p); f0 = 0 means silence.

    tone: (frames, 3) level, tilt and curvature in dB as found by the inversion.
    alternate: strength of every second pulse of the voice. 1 = normal voice; below 1 the
        false vocal folds damp every other pulse, which adds a pitch one octave lower.
    """
    t, f0, p = np.asarray(t, float), np.asarray(f0, float), np.atleast_2d(np.asarray(p, float))
    n = int(round((t[-1] + (t[1] - t[0] if len(t) > 1 else 0.02) / 2) * fs))
    x = np.arange(n) / fs
    on = f0 > 0
    if not on.any():
        return np.zeros(n)
    fi = np.interp(x, t[on], f0[on])
    if vibrato:
        fi = fi * (1 + vibrato * np.sin(2 * np.pi * 5.3 * x))
    rng = np.random.default_rng(seed)
    slow = np.interp(x, np.arange(0, x[-1] + 0.05, 0.02), rng.standard_normal(len(np.arange(0, x[-1] + 0.05, 0.02))))
    phase = 2 * np.pi * np.cumsum(fi * (1 + 0.002 * slow)) / fs
    gate = np.interp(x, t, np.convolve(on.astype(float), [0.25, 0.5, 0.25], "same"))
    if level is not None:
        gate = gate * 10 ** (np.interp(x, t[on], np.asarray(level, float)[on]) / 20)

    half = abs(alternate - 1) > 1e-3
    base = 0.5 if half else 1.0
    idx = np.flatnonzero(on)
    kmax = int(7200 / (f0[on].min() * base))
    ks = np.arange(1, kmax + 1) * base
    F = np.outer(f0[idx], ks)
    H = np.concatenate([speaker.response(p[i], F[j]) for i, j in
                        zip(np.array_split(idx, max(1, len(idx) // 40)), np.array_split(np.arange(len(idx)), max(1, len(idx) // 40)))])
    db = source_db(F)
    if tone is not None:
        o = np.log2(F / 1000)
        c = np.nan_to_num(np.asarray(tone, float)[idx])
        db = db + c[:, 1:2] * o + c[:, 2:3] * (o**2 - 1)
    A = np.abs(H) * 10 ** (db / 20) * np.where(F < 7200, 1, 0)
    if half:
        A = A * np.where(ks % 1 == 0, (1 + alternate) / 2, (1 - alternate) / 2)
    ph = np.unwrap(np.angle(H), axis=0)
    y = np.zeros(n)
    for j, k in enumerate(ks):
        y += np.interp(x, t[idx], A[:, j]) * np.sin(k * phase + np.interp(x, t[idx], ph[:, j]))
    y *= gate
    fade = min(int(0.02 * fs), n // 2)
    y[:fade] *= np.linspace(0, 1, fade); y[-fade:] *= np.linspace(1, 0, fade)
    return 0.8 * y / (np.max(np.abs(y)) + 1e-12)
