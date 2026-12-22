"""Measure the tongue in real-time midsagittal MRI and compare it with an estimate.

Air is dark and tissue is bright. Along each measuring ray of the speaker model we start at
the traced wall and walk through the dark airway until the tongue's bright edge. Bone and
teeth are dark too, which is why the wall itself is traced by hand (speakers/t2.json).
"""
import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

PX_PER_CM = 45.7
ORIGIN = np.array([185.0, 205.0])      # pixel of the model's origin in run 1


def read_movie(path, fps=25):
    """Gray frames (n, h, w) and their times."""
    q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    w, h = (int(v) for v in q.stdout.strip().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-r", str(fps), "-f", "rawvideo", "-pix_fmt",
                          "gray", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    return f, (np.arange(len(f)) + 0.5) / fps


def distinct(frames, t):
    """The movie repeats each MRI image about seven times; keep one of each with its time span."""
    crop = frames[:, :, :].astype(np.int16)
    crop = crop[:, :640]                                  # leave out the frame counter
    d = np.abs(np.diff(crop[:, ::3, ::3], axis=0)).mean((1, 2))
    cut = np.r_[0, np.flatnonzero(d > max(0.6, 0.25 * np.percentile(d, 95))) + 1, len(frames)]
    return [(int((a + b) // 2), t[a] - 0.02, t[b - 1] + 0.02) for a, b in zip(cut[:-1], cut[1:]) if b > a]


def scan_interval(x, fs):
    """Start and end of the scan [s], heard as the scanner's steadiest tone.

    The movies show every image too long, so picture and sound drift apart by up to half a
    second. The scanner hums exactly while it takes the images, which fixes their true times.
    """
    n, hop = 4096, 160
    i = np.arange(0, len(x) - n, hop)
    S = np.abs(np.fft.rfft(x[i[:, None] + np.arange(n)] * np.hanning(n), axis=1))
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f > 1200) & (f < 4000)
    near = median_filter(np.median(S, 0), 41)
    k = np.flatnonzero(band)[np.argmax((np.percentile(S, 20, axis=0) / (near + 1e-9))[band])]
    e = median_filter(S[:, k], 31)
    on = np.flatnonzero(e > 0.5 * np.median(e))
    t = (i + n / 2) / fs
    return t[on[0]], t[on[-1]], f[k]


def hum_only(x, fs, scan):
    """(start, end) of the part where the scanner runs but the singer has not started.

    The scanner hums near 217 Hz, close enough to a singing pitch to be mistaken for one."""
    n = fs // 20
    e = 20 * np.log10(np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1)) + 1e-9)
    t = (np.arange(len(e)) + 0.5) * n / fs
    first = (t > scan[0] + 0.1) & (t < scan[0] + 0.7)
    later = t[(t > scan[0] + 0.7) & (e > np.median(e[first]) + 3)]
    return scan[0] + 0.1, (later[0] if len(later) else scan[1]) - 0.1


@dataclass
class Pose:
    """Maps model centimeters to pixels: rotate, scale, shift."""
    angle: float = 0.0
    dx: float = 0.0
    dy: float = 0.0

    def pixels(self, p):
        p = np.asarray(p, float)
        c, s = np.cos(self.angle), np.sin(self.angle)
        x, y = p[..., 0] * PX_PER_CM, -p[..., 1] * PX_PER_CM
        return np.stack([c * x - s * y + ORIGIN[0] + self.dx, s * x + c * y + ORIGIN[1] + self.dy], -1)


def register(image, reference, box=(150, 20, 620, 190), search=60):
    """Rigid pose of `image` relative to run 1, matched on palate, nose and spine."""
    x0, y0, x1, y1 = box
    ref = gaussian_filter(reference.astype(float), 2)[y0:y1:3, x0:x1:3]
    ref = (ref - ref.mean()) / ref.std()
    im = gaussian_filter(image.astype(float), 2)
    yy, xx = np.mgrid[y0:y1:3, x0:x1:3].astype(float)
    best = (-9, None)

    def score(a, dx, dy):
        c, s = np.cos(a), np.sin(a)
        u, v = xx - ORIGIN[0], yy - ORIGIN[1]
        q = map_coordinates(im, [s * u + c * v + ORIGIN[1] + dy, c * u - s * v + ORIGIN[0] + dx], order=1, mode="nearest")
        return float(((q - q.mean()) / (q.std() + 1e-6) * ref).mean())

    for a in np.radians(np.arange(-8, 8.1, 2)):
        for dx in range(-search, search + 1, 10):
            for dy in range(-search, search + 1, 10):
                k = score(a, dx, dy)
                if k > best[0]: best = (k, (a, dx, dy))
    step = np.array([np.radians(1), 5, 5])
    p = np.array(best[1], float)
    while step[1] > 0.4:
        moved = False
        for i in range(3):
            for sgn in (1, -1):
                q = p.copy(); q[i] += sgn * step[i]
                k = score(*q)
                if k > best[0]: best = (k, tuple(q)); p = q; moved = True
        if not moved: step = step / 2
    return Pose(*p), best[0]


def trace(image, speaker, pose, reach=3.4):
    """Gap [cm] from the wall to the tongue along each ray; nan where no clear edge exists."""
    im = gaussian_filter(image.astype(float), 1.5)
    s = np.arange(-0.25, reach, 0.02)
    pts = pose.pixels(speaker.ray_o[:, None] + speaker.ray_n[:, None] * s[None, :, None])
    v = map_coordinates(im, [pts[..., 1], pts[..., 0]], order=1, mode="nearest")
    gap = np.full(len(v), np.nan)
    for i, r in enumerate(v):
        start = np.argmin(r[: int(0.9 / 0.02)])                         # darkest point near the wall
        lo = r[start]
        far = r[start:]
        hi = np.percentile(far, 85)
        if hi - lo < 25:
            continue
        up = np.flatnonzero(far > lo + 0.5 * (min(hi, 160) - lo))
        if len(up):
            gap[i] = max(s[start + up[0]], 0.0)
    return gap


def measure(path, speaker, reference=None, scan=None):
    """All MRI images of a movie: times, gaps (images, rays), pose, and the mean image."""
    frames, t = read_movie(path)
    keep = distinct(frames, t)
    steady = np.stack([frames[i] for i, _, _ in keep[12:]])
    mean = steady.mean(0)
    pose, score = (Pose(), 1.0) if reference is None else register(mean, reference)
    g = np.stack([trace(frames[i], speaker, pose) for i, _, _ in keep])
    g = median_filter(g, (1, 3))
    span = np.array([(a, b) for _, a, b in keep])
    if scan is not None:                                    # (start, end) of the scan in the sound track
        edge = np.linspace(scan[0], scan[1], len(keep) + 1)
        span = np.stack([edge[:-1], edge[1:]], 1)
    return dict(t=span.mean(1), span=span, gap=g, pose=pose, score=score, mean=mean,
                index=[i for i, _, _ in keep], frames=frames)
