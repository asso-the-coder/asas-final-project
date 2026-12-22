"""From a recording to what the vocal tract model needs: pitch and harmonic levels."""
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FS = 16000


def load(path, fs=FS):
    """Mono signal at fs. Video and formats soundfile cannot read go through ffmpeg."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such recording: {path}")
    try:
        x, rate = sf.read(path, always_2d=True)
    except Exception as e:
        if not shutil.which("ffmpeg"):
            raise ValueError(f"Cannot read {path.name}. Convert it to WAV first, or install ffmpeg.") from e
        run = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(fs),
                              "-f", "f32le", "-"], capture_output=True)
        if run.returncode or not run.stdout:
            raise ValueError(f"No readable sound in {path.name}.") from e
        return np.frombuffer(run.stdout, np.float32).astype(float)
    x = x.mean(1)
    if rate != fs:
        g = gcd(int(rate), fs)
        x = resample_poly(x, fs // g, int(rate) // g)
    if not np.isfinite(x).all():
        x = np.nan_to_num(x)
    return x


@dataclass
class Voice:
    x: np.ndarray            # signal
    fs: int
    t: np.ndarray            # frame centers [s]
    f0: np.ndarray           # pitch [Hz], 0 where there is no voice
    clarity: np.ndarray      # how far harmonics stand above the gaps between them [dB]
    freqs: list              # per frame: harmonic frequencies [Hz]
    level: list              # per frame: harmonic levels [dB]
    floor: list              # per frame: noise level at the harmonics [dB]

    @property
    def voiced(self):
        return self.f0 > 0


def _spectra(x, fs, t, win):
    n = int(win * fs) // 2 * 2
    w = np.hanning(n + 1)[:n]
    pad = np.pad(x, n)
    i = np.round(t * fs).astype(int) + n - n // 2
    nfft = 8192
    out = np.empty((len(t), nfft // 2 + 1), np.float32)
    for a in range(0, len(t), 256):
        fr = pad[i[a:a + 256, None] + np.arange(n)]
        out[a:a + 256] = np.abs(np.fft.rfft(fr * w, nfft)) * 2 / w.sum()
    return out, fs / nfft


def analyze(x, fs=FS, hop=0.04, fmin=70.0, fmax=700.0, top=5000.0, win=0.08, noise=None):
    """Track pitch with a harmonic comb and read off harmonic levels.

    The comb scores a pitch by how far its harmonics rise above the midpoints between them.
    That keeps working in overtone singing, where one high harmonic outshines the pitch.

    noise: optional (start, end) in seconds of a part with only background, such as a scanner's hum.
    """
    x = np.asarray(x, float)
    if len(x) < 0.1 * fs:
        raise ValueError("The recording is shorter than 0.1 s.")
    if np.max(np.abs(x)) < 1e-5:
        raise ValueError("The recording is silent.")
    x = x - x.mean()
    t = np.arange(hop / 2, len(x) / fs, hop)
    S, df = _spectra(x, fs, t, win)
    power = np.sqrt((S[:, int(60 / df):] ** 2).sum(1))
    loud = 20 * np.log10(power + 1e-9)
    ref = np.percentile(loud, 95)

    # steady background: tones and hum that are there in the quietest frames as well
    quiet = loud < max(np.percentile(loud, 8), ref - 45) if noise is None else (t > noise[0]) & (t < noise[1])
    known = quiet.sum() >= 3 and (noise is not None or loud[quiet].mean() < ref - 12)
    bg = np.sqrt((S[quiet] ** 2).mean(0)) if known else np.zeros(S.shape[1])
    P = np.sqrt(np.maximum(S**2 - 1.5 * bg**2, (0.05 * S) ** 2))

    D = 20 * np.log10(P + 1e-7)
    D = np.maximum(D, D.max(1, keepdims=True) - 70)
    cand = np.exp(np.arange(np.log(fmin), np.log(fmax), 0.006))
    K = 14
    score = np.full((len(t), len(cand)), -1e3, np.float32)
    bins = np.arange(S.shape[1])
    for j, f in enumerate(cand):
        k = np.arange(1, K + 1); k = k[k * f < min(3500, fs / 2 - 200)]
        at = lambda q: D[:, np.minimum(np.round(q * f / df).astype(int), len(bins) - 1)]
        up = at(k)
        # looking at thirds and halves catches a pitch taken 2 or 3 times too high
        dn = np.maximum(at(k - 0.5), np.maximum(at(k - 1 / 3), at(k - 2 / 3)))
        w = 1 / np.sqrt(np.arange(1, len(k) + 1))
        score[:, j] = ((np.clip(up - dn, -15, 25)) * w).sum(1) / w.sum()
    # smooth path through the candidates
    voice_ok = loud > ref - 32
    if bg.any():                                            # must stand clear of the room or scanner hum
        voice_ok &= loud > loud[quiet].mean() + (8 if noise is None else 3.5)    # a known hum is already taken out
    jump = np.abs(np.log(cand)[:, None] - np.log(cand)[None]) * 25
    cost = -score
    acc, back = cost[0].copy(), np.zeros(score.shape, int)
    for i in range(1, len(t)):
        m = acc[None] + np.minimum(jump, 9)
        back[i] = m.argmin(1)
        acc = cost[i] + m[np.arange(len(cand)), back[i]]
    path = np.empty(len(t), int); path[-1] = acc.argmin()
    for i in range(len(t) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    clarity = score[np.arange(len(t)), path]
    f0 = cand[path]

    freqs, level, floor = [], [], []
    n = int(win * fs) // 2 * 2
    for i in range(len(t)):
        # refine the pitch on the strong harmonics
        for _ in range(2):
            k = np.arange(1, int(min(top, fs / 2 - 100) / f0[i]) + 1)
            half = max(2, int(0.25 * f0[i] / df))
            c = np.round(k * f0[i] / df).astype(int)
            q = np.clip(c[:, None] + np.arange(-half, half + 1), 1, len(bins) - 2)
            b = np.take_along_axis(q, P[i][q].argmax(1)[:, None], 1)[:, 0]
            y = np.log(P[i][np.stack([b - 1, b, b + 1])] + 1e-9)
            den = y[0] - 2 * y[1] + y[2]
            off = np.clip(np.where(np.abs(den) > 1e-6, 0.5 * (y[0] - y[2]) / np.where(np.abs(den) > 1e-6, den, 1), 0), -0.5, 0.5)
            pk = (b + off) * df
            amp = np.exp(y[1] - 0.25 * (y[0] - y[2]) * off)
            w = amp**2 * k**2
            if len(k) > 1 and w.sum() > 0:
                f0[i] = np.clip((w * pk / k).sum() / w.sum(), f0[i] * 0.985, f0[i] * 1.015)
        mid = np.clip(np.round((k - 0.5) * f0[i] / df).astype(int), 0, len(bins) - 1)
        mid2 = np.clip(np.round((k + 0.5) * f0[i] / df).astype(int), 0, len(bins) - 1)
        fl = np.sqrt((P[i][mid] ** 2 + P[i][mid2] ** 2) / 2 + 1.5 * bg[c] ** 2)
        freqs.append(k * f0[i]); level.append(20 * np.log10(amp + 1e-7)); floor.append(20 * np.log10(fl + 1e-7))
    good = voice_ok & (clarity > 6.0)
    for a in range(1, len(good) - 1):                       # fill one-frame holes, drop specks
        if good[a - 1] and good[a + 1]: good[a] = True
    for a in range(1, len(good) - 1):
        if not good[a - 1] and not good[a + 1]: good[a] = False
    return Voice(x, fs, t, np.where(good, f0, 0.0), clarity, freqs, level, floor)
