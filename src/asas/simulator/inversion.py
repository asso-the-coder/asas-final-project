"""Estimate the vocal tract from a recording (analysis by synthesis).

For every frame we look for articulator settings whose tube, driven by a voice source,
reproduces the measured harmonic levels. Many shapes can sound alike, so the search also
prefers settings that are common in MRI data and that change smoothly over time.

1. A codebook of ~40 000 plausible shapes gives every frame a list of candidates.
2. A Viterbi search picks the smoothest sequence of candidates.
3. Gauss-Newton refines every frame, tied to its neighbors.
4. The curvature at the solution gives the uncertainty of the shape.
"""
import hashlib
import json
import os
import pathlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import anatomy
from .anatomy import HI, IX, LO, NAMES, Speaker

GRID = np.arange(60.0, 5400.0, 20.0)
SIGMA = 5.0              # expected model error per harmonic [dB]
# Source and microphone: level, tilt [dB/oct] and curvature are free, with these priors
NUIS_SD = np.array([200.0, 3.0, 1.5])
RATE = 7.0               # how fast settings may change: prior sd per second^0.5 (in units of sd)
VERSION = 7
# How strongly to trust typical shapes, chosen per speaker file ("fit"); see docs/simulator
FIT = dict(prior_w=2.5, closure=0.0, tone=True, quiet=(55, 30))


def source_db(f):
    """Voice source and lip radiation: -12 dB/octave from the folds, +6 from radiation."""
    return -6.0 * np.log2(np.maximum(f, 1) / 500.0)


def _db(h):
    return 20 * np.log10(np.abs(h) + 1e-9)


def _cache(speaker, kind, size=40000, seed=1):
    """Where a speaker's shape library is kept; any change of the geometry gives a new file."""
    data = {k: v for k, v in speaker.data.items() if k not in ("profile", "about", "start_prior", "fit")}
    key = hashlib.sha1(json.dumps([data, speaker.scale, size, seed, VERSION, anatomy.PARAMS],
                                  sort_keys=True).encode()).hexdigest()[:16]
    cache = pathlib.Path(os.environ.get("ASAS_CACHE", pathlib.Path(tempfile.gettempdir()) / "asas_simulator"))
    return cache / f"{kind}_{speaker.name}_{key}.npz"


def _store(path, **arrays):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    except OSError:
        pass                                                 # no cache: slower, still correct


def codebook(speaker, size=40000, seed=1, progress=None):
    """Random plausible shapes and their responses on GRID (cached on disk)."""
    path = _cache(speaker, "codebook", size, seed)
    if path.is_file():
        try:
            z = np.load(path)
            return z["p"], z["h"]
        except Exception:
            path.unlink(missing_ok=True)
    rng = np.random.default_rng(seed)
    p = speaker.mean + 1.5 * rng.standard_normal((size, len(NAMES))) @ np.linalg.cholesky(speaker.cov).T
    p[:, IX["velum"]] = np.where(rng.random(size) < 0.75, 0, np.abs(p[:, IX["velum"]]) * 2)
    p[0] = speaker.mean
    p = np.clip(p, LO, HI)
    # drop shapes where the tongue passes far through the wall
    ok = np.concatenate([speaker.gaps(q)[0].min(1) > -0.5 for q in np.array_split(p, 80)])
    p = p[ok]
    parts = np.array_split(np.arange(len(p)), max(1, len(p) // 250))
    done = [0]

    def work(i):
        h = _db(speaker.response(p[i], GRID)).astype(np.float32)
        done[0] += 1
        if progress:
            progress(done[0] / len(parts), "Building the shape library (first run only)")
        return h

    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        h = np.concatenate(list(ex.map(work, parts)))
    _store(path, p=p.astype(np.float32), h=h)
    return p, h


@dataclass
class Frame:
    f: np.ndarray       # harmonic frequencies
    y: np.ndarray       # levels minus the average source
    w: np.ndarray       # weights (sum = effective number of observations)
    B: np.ndarray       # nuisance basis: level, tilt, curvature


def observe(f, level, floor, top, quiet=(55, 30)):
    """Pick usable harmonics and weigh them: strong and clear ones count most.

    quiet: harmonics this many dB below the strongest count nothing, rising to full weight over the next dB."""
    keep = f < top
    f, level, floor = f[keep], level[keep], floor[keep]
    ref = level.max()
    snr = np.clip((level - floor) / 12, 0, 1)
    loud = np.clip((level - (ref - quiet[0])) / quiet[1], 0.05, 1)
    w = snr * loud
    # closely spaced harmonics carry overlapping information
    spacing = np.gradient(f) if len(f) > 1 else np.array([100.0])
    w = w * np.clip(spacing / 150.0, 0.3, 1.0)
    o = np.log2(f / 1000.0)
    return Frame(f, level - source_db(f), np.maximum(w, 1e-4), np.stack([np.ones_like(o), o, o**2 - 1], 1))


def _tone(frames, H, grid, prior, limit=80):
    """Average tilt and curvature of this voice and microphone, from the best rough matches."""
    got = []
    for i in np.linspace(0, len(frames) - 1, min(limit, len(frames))).round().astype(int):
        fr = frames[i]
        wide = Frame(fr.f, fr.y, fr.w, fr.B)
        c = _codebook_cost(wide, H, grid, np.array([200.0, 8.0, 4.0])) + prior
        k = int(c.argmin())
        r = fr.y - np.interp(fr.f, grid, H[k])
        W = fr.w[:, None] * fr.B / SIGMA**2
        got.append(np.linalg.solve(fr.B.T @ W + np.diag(1 / np.array([200.0, 8.0, 4.0]) ** 2), W.T @ r))
    return np.r_[0.0, np.median(got, 0)[1:]]


def _profile(fr, sd=NUIS_SD):
    """Projection that removes the best level, tilt and curvature: r -> S r with |S r|^2 = cost."""
    A = np.sqrt(fr.w)[:, None] * fr.B / SIGMA
    M = A.T @ A + np.diag(1 / sd**2)
    sq = np.sqrt(fr.w) / SIGMA
    Q = np.eye(len(fr.f)) - A @ np.linalg.solve(M, A.T)
    L = np.linalg.cholesky(Q + 1e-9 * np.eye(len(Q))).T
    return L * sq[None, :]


def _prior(speaker, P):
    d = P - speaker.mean
    return np.einsum("ij,jk,ik->i", d, speaker.prec, d)


def _codebook_cost(fr, H, grid, sd=NUIS_SD):
    i = np.clip((fr.f - grid[0]) / (grid[1] - grid[0]), 0, len(grid) - 1.001)
    a = i.astype(int); b = (i - a).astype(np.float32)
    m = H[:, a] * (1 - b) + H[:, a + 1] * b
    r = (fr.y.astype(np.float32) - m) @ _profile(fr, sd).astype(np.float32).T
    return (r**2).sum(1)


@dataclass
class Result:
    speaker: Speaker
    t: np.ndarray
    voiced: np.ndarray
    f0: np.ndarray
    p: np.ndarray             # settings per frame (nan where unvoiced)
    gap: np.ndarray           # midsagittal gap [cm] per ray
    gap_sd: np.ndarray        # its uncertainty (1 sd)
    p_sd: np.ndarray
    error: np.ndarray         # weighted rms misfit of the harmonics [dB]
    nuisance: np.ndarray      # level, tilt, curvature
    hop: float
    alternate: np.ndarray = None   # strength of every second pulse of the voice; 1 = regular voice


def _pack(frames):
    """Pad the frames to equal length so that they can be solved in one batch."""
    n, k = len(frames), max(len(f.f) for f in frames)
    F, Y, S = np.full((n, k), 1000.0), np.zeros((n, k)), np.zeros((n, k, k))
    for i, fr in enumerate(frames):
        m = len(fr.f)
        F[i, :m], Y[i, :m], S[i, :m, :m] = fr.f, fr.y, _profile(fr)
    return F, Y, S


def _run(speaker, q, F):
    """Responses in dB for many (settings, frequency row) pairs, spread over the cores."""
    parts = np.array_split(np.arange(len(q)), max(1, len(q) // 200))
    if len(parts) == 1:
        return _db(speaker.response(q, F))
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        return np.concatenate(list(ex.map(lambda i: _db(speaker.response(q[i], F[i])), parts)))


def _tightest(speaker, q):
    """How far the tongue passes through the wall (sum over rays, <= 0), and the narrowest
    gap from the throat to the hard palate (the tongue tip may close)."""
    g = speaker.gaps(q)[0]
    return np.minimum(g - 0.02, 0).sum(1), np.maximum(g[:, : int(0.8 * g.shape[1])].min(1), 0.03)


def _blocked(through, tight, weight):
    """Penalty for tongue-wall distances that a voiced sound rarely has: passing through the
    wall is always punished; with weight > 0 so is an almost closed airway (it would hiss)."""
    return 1.5 * through - weight * np.maximum(np.log(0.25 / tight), 0)


def _closed(speaker, P, weight):
    """The same penalty for the whole shape library."""
    if not weight:
        return 0.0
    path = _cache(speaker, "gaps")
    if path.is_file():
        z = np.load(path)
        if len(z["tight"]) == len(P):
            return _blocked(z["through"], z["tight"], weight) ** 2
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as ex:
        got = list(ex.map(lambda q: _tightest(speaker, q), np.array_split(P, 160)))
    through, tight = (np.concatenate(v) for v in zip(*got))
    _store(path, through=through, tight=tight)
    return _blocked(through, tight, weight) ** 2


def _solve(speaker, frames, p0, link, steps, prior_w, tell=None, seen=None, seen_sd=0.15, closure=0.0):
    """Refine all frames together; `link` couples neighbors. Damped Gauss-Newton.

    seen: optional measured gaps (frames, rays; nan = not measured) that the shape should also match.
    Odd and even frames take turns, so a frame's neighbors stand still while it moves.
    """
    n, d = p0.shape
    p, sd, mu = p0.copy(), speaker.sd, speaker.mean
    F, Y, S = _pack(frames)
    lam = np.full(n, 0.3)
    A_all = np.zeros((n, d, d))
    left, right = np.r_[0.0, link], np.r_[link, 0.0]

    def wall(q):
        return _blocked(*_tightest(speaker, q), closure)

    def resid(q, i):
        r = np.einsum("ijk,ik->ij", S[i], Y[i] - _run(speaker, q, F[i]))
        if seen is None:
            return r
        d = (np.clip(speaker.gaps(q)[0], -0.5, 5) - seen[i]) / seen_sd / np.sqrt(4)     # ~4 rays = 1 independent
        return np.concatenate([r, np.nan_to_num(d)], 1)

    def cost(q, i, pull, wp):
        r = resid(q, i)
        return ((r**2).sum(1) + wall(q) ** 2 + prior_w * _prior(speaker, q)
                + ((wp[:, None] * q**2 - 2 * q * pull) / sd**2).sum(1))

    for s in range(steps):
        for odd in (0, 1):
            i = np.arange(odd, n, 2)
            if not len(i):
                continue
            pull = np.zeros((len(i), d))
            pull += left[i][:, None] * p[np.maximum(i - 1, 0)] + right[i][:, None] * p[np.minimum(i + 1, n - 1)]
            wp = left[i] + right[i]
            e = np.where(p[i] + 0.02 * sd > HI, -0.02 * sd, 0.02 * sd)
            q = p[i][:, None] + np.concatenate([np.zeros((len(i), 1, d)), e[:, :, None] * np.eye(d)], 1)
            ii = np.repeat(i, d + 1)
            q = q.reshape(-1, d)
            r = resid(q, ii).reshape(len(i), d + 1, -1)
            c = wall(q).reshape(len(i), d + 1)
            J = (r[:, 1:] - r[:, :1]) / e[:, :, None]       # (m, d, K)
            Jc = (c[:, 1:] - c[:, :1]) / e
            A = J @ J.transpose(0, 2, 1) + Jc[:, :, None] * Jc[:, None, :]
            A += prior_w * speaker.prec + wp[:, None, None] * np.diag(1 / sd**2)
            g = (np.einsum("mdk,mk->md", J, r[:, 0]) + Jc * c[:, :1] + prior_w * (p[i] - mu) @ speaker.prec
                 + (wp[:, None] * p[i] - pull) / sd**2)
            A_all[i] = A
            now = cost(p[i], i, pull, wp)
            todo = np.arange(len(i))
            for _ in range(5):
                At = A[todo] + lam[i[todo]][:, None, None] * (A[todo] * np.eye(d))
                x = np.clip(p[i[todo]] - np.linalg.solve(At, g[todo][:, :, None])[:, :, 0], LO, HI)
                new = cost(x, i[todo], pull[todo], wp[todo])
                win = new < now[todo]
                k = todo[win]
                p[i[k]] = x[win]
                lam[i[k]] = np.maximum(lam[i[k]] * 0.4, 1e-3)
                todo = todo[~win]
                lam[i[todo]] = np.minimum(lam[i[todo]] * 4, 1e4)
                if not len(todo):
                    break
        if tell:
            tell((s + 1) / steps)
    return p, A_all


def _odd_drop(fr, r, f0):
    """How far odd harmonics lie below even ones [dB], next to what the tube predicts."""
    k = np.round(fr.f / f0).astype(int)
    good = fr.w > 0.1 * fr.w.max()
    a, b = r[good & (k % 2 == 1)], r[good & (k % 2 == 0)]
    return np.median(b) - np.median(a) if min(len(a), len(b)) >= 3 else 0.0


def _alternation(drop, voiced, width=7, least=5.0):
    """Pulse strengths 1, a, 1, a, ... give odd harmonics of the period-doubled pitch that are
    (1 - a)/(1 + a) times the even ones. Steady drops below `least` dB count as a regular voice."""
    out = np.where(voiced, 1.0, np.nan)
    idx = np.flatnonzero(voiced)
    d = drop[idx]
    d = np.array([np.median(d[max(0, i - width // 2): i + width // 2 + 1]) for i in range(len(d))])
    q = 10 ** (-d / 20)
    out[idx] = np.where(d > least, (1 - q) / (1 + q), 1.0)
    return out


def estimate_scale(voice, name="male", top=4500.0, scales=np.arange(0.74, 1.121, 0.02), limit=60):
    """Overall size of an unknown singer's tract relative to the template."""
    sp = Speaker.load(name)
    P, H = codebook(sp)
    idx = np.flatnonzero(voice.voiced)
    idx = idx[np.linspace(0, len(idx) - 1, min(limit, len(idx))).round().astype(int)]
    fit = {**FIT, **sp.data.get("fit", {})}
    prior = _prior(sp, P) + _closed(sp, P, fit["closure"])
    total = np.zeros(len(scales))
    for i in idx:
        fr = observe(voice.freqs[i], voice.level[i], voice.floor[i], top, fit["quiet"])
        for j, s in enumerate(scales):                       # a smaller tract = the same response, shifted up
            g = Frame(fr.f * s, fr.y, fr.w, fr.B)
            c = _codebook_cost(g, H, GRID) + prior
            total[j] += np.partition(c, 30)[:30].mean()
    total += ((scales - 0.92) / 0.08) ** 2 * 0.5 * len(idx) ** 0.5
    return float(scales[total.argmin()]), total


def invert(voice, speaker="male", scale=None, top=4500.0, prior_w=None, smooth=1.0, steps=10, topk=60,
           progress=None, seen=None):
    """Settings for every voiced frame of a recording."""
    say = progress or (lambda a, b: None)
    if not voice.voiced.any():
        raise ValueError("No steady voice was found in this recording.")
    if isinstance(speaker, str):
        if scale is None:
            say(0.0, "Estimating the size of the vocal tract")
            scale = estimate_scale(voice, speaker, top)[0] if speaker == "male" else 1.0
        speaker = Speaker.load(speaker, scale)
    fit = {**FIT, **speaker.data.get("fit", {})}
    prior_w = fit["prior_w"] if prior_w is None else prior_w
    base = Speaker(speaker.data, 1.0) if speaker.scale != 1 else speaker
    P, H = codebook(base, progress=progress)
    grid = GRID / speaker.scale
    hop = float(np.median(np.diff(voice.t))) if len(voice.t) > 1 else 0.04

    idx = np.flatnonzero(voice.voiced)
    frames = [observe(voice.freqs[i], voice.level[i], voice.floor[i], top, fit["quiet"]) for i in idx]
    prior = prior_w * _prior(speaker, P) + _closed(base, P, fit["closure"])
    Z = (P / speaker.sd).astype(np.float32)
    say(0.1, "Matching every frame with the shape library")
    tone = _tone(frames, H, grid, prior) if fit["tone"] else np.zeros(3)
    frames = [Frame(fr.f, fr.y - fr.B @ tone, fr.w, fr.B) for fr in frames]
    cand, cost = [], []
    for fr in frames:
        c = _codebook_cost(fr, H, grid) + prior
        k = np.argpartition(c, topk)[:topk]
        cand.append(k); cost.append(c[k])
    # Viterbi over the candidates
    dt = np.diff(voice.t[idx])
    link = smooth / (RATE**2 * np.maximum(dt, hop))
    link = np.where(dt > 0.5, 0.0, link)                     # a pause resets the shape
    acc, back = cost[0], []
    for i in range(1, len(idx)):
        D = ((Z[cand[i]][:, None] - Z[cand[i - 1]][None]) ** 2).sum(-1) * link[i - 1]
        m = D + acc[None]
        back.append(m.argmin(1)); acc = cost[i] + m.min(1)
    j = int(acc.argmin()); path = [j]
    for b in reversed(back):
        j = int(b[j]); path.append(j)
    path = path[::-1]
    p0 = np.array([P[cand[i][j]] for i, j in enumerate(path)], float)

    say(0.3, "Fine-tuning the shapes")
    p, A = _solve(speaker, frames, p0, link, steps, prior_w,
                  lambda q: say(0.3 + 0.6 * q, "Fine-tuning the shapes"),
                  None if seen is None else np.asarray(seen)[idx], closure=fit["closure"])

    # uncertainty: inverse curvature, carried over to the gap profile
    cov = np.linalg.inv(A + 1e-9 * np.eye(A.shape[1]))
    n, m = len(voice.t), len(speaker.ray_o)
    out = Result(speaker, voice.t, voice.voiced.copy(), voice.f0, np.full((n, len(NAMES)), np.nan),
                 np.full((n, m), np.nan), np.full((n, m), np.nan), np.full((n, len(NAMES)), np.nan),
                 np.full(n, np.nan), np.full((n, 3), np.nan), hop)
    odd = np.full(n, np.nan)
    for i, q, C, fr in zip(idx, p, cov, frames):
        e = 0.05 * speaker.sd
        g = np.minimum(speaker.gaps(np.vstack([q, q + np.diag(e)]))[0], 6.0 * speaker.scale)    # rays that miss the tongue
        G = (g[1:] - g[0]) / e[:, None]
        out.p[i], out.gap[i] = q, g[0]
        out.gap_sd[i] = np.sqrt(np.einsum("ij,ik,kj->j", G, C, G))
        out.p_sd[i] = np.sqrt(np.diag(C))
        r = fr.y - _db(speaker.response(q, fr.f)[0])
        W = fr.w[:, None] * fr.B / SIGMA**2
        c = np.linalg.solve(fr.B.T @ W + np.diag(1 / NUIS_SD**2), W.T @ r)
        out.nuisance[i] = c + tone
        out.error[i] = np.sqrt((fr.w * (r - fr.B @ c) ** 2).sum() / fr.w.sum())
        odd[i] = _odd_drop(fr, r - fr.B @ c, voice.f0[i])
    out.alternate = _alternation(odd, voice.voiced)
    say(1.0, "Done")
    return out
