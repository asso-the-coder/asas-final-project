"""Acoustics of the vocal tract: a lossy tube with side branches.

The airway is a chain of short cylinders from the glottis to the lips. Each one is a
transmission-line section (Flanagan 1972; Sondhi & Schroeter 1987) with losses from
air friction, heat conduction and yielding walls. Closed or open side branches (nose,
piriform fossae, space under the tongue) hang off the main tube at given joints.

Everything is vectorized: areas may have shape (batch, sections) and results then have
shape (batch, frequencies). Units are CGS: cm, g, s.
"""
from dataclasses import dataclass

import numpy as np

RHO = 1.14e-3      # air density at 35 C [g/cm^3]
C = 3.5e4          # speed of sound at 35 C, humid air [cm/s]
MU = 1.86e-4       # viscosity [g/(cm s)]
HEAT = 5.5e-5      # heat conduction [cal/(cm s K)]
CP = 0.24          # specific heat [cal/(g K)]
ETA = 1.4          # adiabatic constant
WALL_M, WALL_R, WALL_K = 1.5, 1600.0, 3.0e5   # soft-tissue wall, per cm^2
SHAPE = 1.6        # perimeter relative to a circle of the same area (real sections are flat)


@dataclass
class Branch:
    """A side tube joined to the main tract just above section `at` (0 = at the glottis).

    area, length: (sections,) or (batch, sections), listed from the joint outward.
    open_end: True for the nose (radiates sound), False for a closed pocket.
    port: opening area of the joint; 0 disconnects the branch. None = no extra port.
    sinus: optional (joint index, resonance Hz, bandwidth Hz, neck inertance) Helmholtz pocket.
    """
    at: object
    area: object
    length: object
    open_end: bool = False
    port: object = None
    sinus: tuple = ()


def _line(area, length, w, walls):
    """cosh, sinh and characteristic impedance of one section. area, length: (batch, 1)."""
    s = SHAPE * 2 * np.sqrt(np.pi * area)
    sq = np.sqrt(w)
    z = s / area**2 * np.sqrt(RHO * MU / 2) * sq + 1j * w * RHO / area
    y = s * (ETA - 1) / (RHO * C**2) * np.sqrt(HEAT / (2 * CP * RHO)) * sq + 1j * w * area / (RHO * C**2)
    if walls == "soft":
        y = y + s / (WALL_R + 1j * w * WALL_M + WALL_K / (1j * w))
    g = np.sqrt(z * y)
    zc = np.sqrt(z / y)
    e = np.exp(g * length)
    return (e + 1 / e) / 2, (e - 1 / e) / 2, zc


def radiation(area, w):
    """Radiation load of an opening: a piston in a baffle (parallel R and L)."""
    r = 128 * RHO * C / (9 * np.pi**2 * area)
    x = 1j * w * 8 * RHO / (3 * np.pi * np.sqrt(np.pi * area))
    return r * x / (r + x)


def _branch(b, w, walls, batch):
    """Input impedance of a side branch and its output/input flow ratio."""
    area = np.broadcast_to(np.atleast_2d(np.asarray(b.area, float)), (batch, np.shape(b.area)[-1]))
    leng = np.broadcast_to(np.atleast_2d(np.asarray(b.length, float)), area.shape)
    area = np.maximum(area, 1e-3)
    z = radiation(area[:, -1:], w) if b.open_end else np.full((batch, w.shape[1]), 1e9 + 0j)
    t = np.ones((batch, w.shape[1]), complex)
    for i in range(area.shape[1] - 1, -1, -1):
        ch, sh, zc = _line(area[:, i:i + 1], leng[:, i:i + 1], w, walls)
        d = sh / zc * z + ch
        z, t = (ch * z + zc * sh) / d, t / d
        if b.sinus and b.sinus[0] == i:
            _, f0, bw, m = b.sinus
            zs = m * (2 * np.pi * bw + 1j * (w - (2 * np.pi * f0) ** 2 / w))
            t = t * zs / (zs + z)
            z = z * zs / (zs + z)
    if b.port is not None:
        p = np.reshape(np.broadcast_to(np.asarray(b.port, float), (batch,)), (batch, 1))
        q = np.maximum(p, 1e-4)
        z = z + 1j * w * RHO * 1.0 / q + 8 * np.pi * MU * 1.0 / q**2
        shut = p < 1e-3
        z = np.where(shut, 1e9, z)
        t = np.where(shut, 0, t)
    return z, t


def tract_response(area, length, freqs, branches=(), walls="soft", glottis=None, field=False):
    """Flow out of the lips and nostrils for unit flow from the voice source.

    area, length: (sections,) or (batch, sections), glottis first.
    freqs: (F,) or one row per batch item (batch, F).
    glottis: None for a hard glottis, or (resistance, inertance) of its impedance.
    field=True also returns the pressure at each section boundary (batch, sections+1, freqs).
    """
    single = np.ndim(area) == 1
    area = np.maximum(np.atleast_2d(np.asarray(area, float)), 1e-3)
    n, m = area.shape
    length = np.broadcast_to(np.atleast_2d(np.asarray(length, float)), (n, m))
    w = 2 * np.pi * np.maximum(np.atleast_2d(np.asarray(freqs, float)), 1.0)
    ready = [(np.broadcast_to(np.asarray(b.at), (n,)), b.open_end, *_branch(b, w, walls, n)) for b in branches]

    z = radiation(area[:, -1:], w)
    lips = np.ones((n, w.shape[1]), complex)     # lip flow / flow entering section i
    nose = np.zeros_like(lips)
    ratios, zs = [], [z]
    for i in range(m - 1, -1, -1):
        for at, opens, zb, tb in ready:          # joint above section i
            on = (at == i)[:, None]
            if on.any():
                share = np.where(on, zb / (zb + z), 1.0)
                lips = lips * share
                nose = nose * share + (np.where(on, (1 - share) * tb, 0) if opens else 0)
                z = z * share
                if field:
                    ratios.append((i, share))
        ch, sh, zc = _line(area[:, i:i + 1], length[:, i:i + 1], w, walls)
        d = sh / zc * z + ch
        lips, nose = lips / d, nose / d
        z = (ch * z + zc * sh) / d
        if field:
            ratios.append((i, 1 / d)); zs.append(z)
    if glottis is not None:
        zg = glottis[0] + 1j * w * glottis[1]
        k = zg / (zg + z)
        lips, nose = lips * k, nose * k
    out = lips + nose
    if not field:
        return out[0] if single else out
    # pressure = impedance x flow, marching up from the glottis
    p = np.empty((n, m + 1, w.shape[1]), complex)
    u = np.ones((n, w.shape[1]), complex) * (k if glottis is not None else 1)
    zs = zs[::-1]
    p[:, 0] = zs[0] * u
    for i in range(m):
        for j, r in reversed([x for x in ratios if x[0] == i]):
            u = u * r
        p[:, i + 1] = zs[i + 1] * u
    return (out[0], p[0]) if single else (out, p)


def peaks(freqs, h, lo=150.0, hi=6000.0, n=6):
    """Resonances (Hz, dB, -3 dB bandwidth) of one response, by parabolic peak picking."""
    d = 20 * np.log10(np.abs(h) + 1e-12)
    out = []
    for i in range(1, len(d) - 1):
        if d[i] > d[i - 1] and d[i] >= d[i + 1] and lo <= freqs[i] <= hi:
            a, b, c = d[i - 1:i + 2]
            s = 0.5 * (a - c) / (a - 2 * b + c)
            top = b - 0.25 * (a - c) * s
            step = freqs[i + 1] - freqs[i]
            l = i
            while l > 0 and d[l] > top - 3: l -= 1
            r = i
            while r < len(d) - 1 and d[r] > top - 3: r += 1
            out.append((freqs[i] + s * step, top, freqs[r] - freqs[l]))
    return out[:n]
