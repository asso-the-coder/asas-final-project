"""Area functions from the MRI surface meshes of the Dresden Vocal Tract Dataset (CC0).

Method: solve Laplace's equation on the airway wall (0 at the glottis rim, 1 at the lip
rim). Its level curves are cross-sections that follow the bend, and closed side pockets
drop out by themselves. Then compare tube-model resonances with the measured ones.

Usage: python scripts/dvtd_area_functions.py   (needs data/raw/dvtd, see docs/simulator/RESOURCES.md)
"""
import pathlib
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asas.simulator import acoustics as ac  # noqa: E402

DATA = ROOT / "data/raw/dvtd"


def load_stl(path):
    raw = np.fromfile(path, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), offset=84)
    v = raw["v"].reshape(-1, 3)
    u, inv = np.unique(np.round(v, 4), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    return u, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


def rims(f, n):
    """Open boundary loops, largest first."""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]
    g = coo_matrix((np.ones(len(b)), (b[:, 0], b[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    ids = np.unique(b)
    return sorted((ids[lab[ids] == k] for k in np.unique(lab[ids])), key=len, reverse=True)


def harmonic(v, f, low, high):
    """Laplace solution on the surface (cotangent weights)."""
    n = len(v)
    w = np.zeros(0); r = c = np.zeros(0, int)
    for a, b, o in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        p, q = v[f[:, a]] - v[f[:, o]], v[f[:, b]] - v[f[:, o]]
        cot = np.einsum("ij,ij->i", p, q) / (np.linalg.norm(np.cross(p, q), axis=1) + 1e-9)
        cot = np.clip(cot, 0.02, 20)
        r, c, w = np.r_[r, f[:, a]], np.r_[c, f[:, b]], np.r_[w, cot]
    W = coo_matrix((np.r_[w, w], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()
    L = diags(np.asarray(W.sum(1)).ravel()) - W
    u = np.zeros(n); u[high] = 1
    fixed = np.zeros(n, bool); fixed[low] = fixed[high] = True
    _, lab = connected_components(W, directed=False)
    fixed |= lab != lab[low[0]]
    free = ~fixed
    u[free] = spsolve(L[free][:, free].tocsc(), -(L[free][:, fixed] @ u[fixed]))
    return u


def contour(v, f, u, level):
    """Segments (k, 2, 3) of the level curve, oriented so that vector areas add up."""
    uf = u[f] - level
    pts = []
    for sgn in (1, -1):                       # one vertex alone on its side
        s = np.sign(uf) * sgn
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            m = (s[:, a] > 0) & (s[:, b] <= 0) & (s[:, c] <= 0)
            if not m.any(): continue
            t = f[m]; w = uf[m]
            p = v[t[:, a]] + (v[t[:, b]] - v[t[:, a]]) * (w[:, a] / (w[:, a] - w[:, b]))[:, None]
            q = v[t[:, a]] + (v[t[:, c]] - v[t[:, a]]) * (w[:, a] / (w[:, a] - w[:, c]))[:, None]
            pts.append(np.stack([p, q] if sgn > 0 else [q, p], 1))
    return np.concatenate(pts)


def outline(cen, sag):
    """Midsagittal walls: (n, 4) = outer x, y, inner x, y in cm; x grows backward, y up."""
    t = np.gradient(cen, axis=0)[:, 1:]
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)             # points to the back / roof side
    out = []
    for c, q, k in zip(cen, sag, nrm):
        if len(q) < 2:
            continue
        r = (q[:, 1:] - c[1:]) @ k
        o, i = q[r.argmax()], q[r.argmin()]
        out.append([-o[1], o[2], -i[1], i[2]])
    return np.array(out) / 10


def area_function(path, sections=60):
    """(centerline position [cm], area [cm^2], midsagittal height [cm]) glottis to lips."""
    v, f = load_stl(path)
    big = [l for l in rims(f, len(v)) if len(l) > 20][:2]
    if len(big) < 2:
        return None
    lip, glo = big
    if v[lip][:, 1].mean() < v[glo][:, 1].mean():      # lips are in front (+y)
        lip, glo = glo, lip
    u = harmonic(v, f, glo, lip)
    levels = np.quantile(u[(u > 0) & (u < 1)], np.linspace(0.002, 0.998, 400))
    cen, area, hgt, sag = [], [], [], []
    xmid = np.median(v[:, 0])
    for q in levels:
        s = contour(v, f, u, q)
        l = np.linalg.norm(s[:, 1] - s[:, 0], axis=1)
        m = (s.mean(1) * l[:, None]).sum(0) / l.sum()
        area.append(np.linalg.norm(np.cross(s[:, 0] - m, s[:, 1] - m).sum(0)) / 2)
        cen.append(m)
        mid = s.mean(1)[np.abs(s.mean(1)[:, 0] - xmid) < 1.5]
        sag.append(s.mean(1)[np.abs(s.mean(1)[:, 0] - m[0]) < 1.5])
        hgt.append(max(np.linalg.norm(mid - k, axis=1).max() for k in mid) if len(mid) > 1 else np.nan)
    cen = np.array(cen); k = np.ones(9) / 9
    pad = np.pad(cen, ((4, 4), (0, 0)), "edge")
    cen = np.stack([np.convolve(pad[:, i], k, "valid") for i in range(3)], 1)
    x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cen, axis=0), axis=1))] / 10
    g = np.linspace(0, x[-1], sections + 1); g = (g[1:] + g[:-1]) / 2
    return g, np.interp(g, x, np.array(area) / 100), np.interp(g, x, np.array(hgt) / 10), x[-1], outline(cen, sag)


def measured(folder):
    d = np.loadtxt(next(folder.glob("*vvtf-measured.txt")), skiprows=1)
    return d[:, 0], d[:, 1]


if __name__ == "__main__":
    from scipy.ndimage import gaussian_filter1d
    out, err, e2 = {}, [], []
    for p in sorted(DATA.glob("subject-*/*/*inner-surface.stl")):
        name = p.parent.name
        got = area_function(p)
        if got is None:
            print(f"{name:26s} skipped: the mesh has no open glottis rim")
            continue
        g, a, d, L, sag = got
        fm, hm = measured(p.parent)
        k = fm < 6000
        pk = [q for q in ac.peaks(fm[k], gaussian_filter1d(hm[k], 8), hi=4500, n=9) if q[2] < 400]
        h = ac.tract_response(a, np.full(len(a), L / len(a)), fm[k], walls="rigid")
        mk = ac.peaks(fm[k], h, hi=4500, n=4)
        fem = np.loadtxt(next(p.parent.glob("*vvtf-calculated.txt")))
        ck = [q for q in ac.peaks(fem[:, 0], fem[:, 1], hi=4500, n=9)]
        near = lambda y, ref: min(ref, key=lambda x: abs(np.log(x[0] / y[0])))   # nearest measured peak
        e = [100 * (y[0] / near(y, pk)[0] - 1) for y in mk]
        e2.append(([100 * (y[0] / near(y, ck)[0] - 1) for y in mk] + [np.nan] * 4)[:4])
        err.append((e + [np.nan] * 4)[:4])
        out[name] = np.vstack([np.r_[L, g], np.r_[0, a], np.r_[0, d]])
        out[name + "/walls"] = sag
        print(f"{name:26s} L={L:5.2f} measured", [round(q[0]) for q in pk], "model", [round(q[0]) for q in mk],
              "err%", np.round(e, 1).tolist())
    err = np.array(err)
    print("median |error| % F1..F4:", np.nanmedian(np.abs(err), 0).round(1), " all:", np.nanmedian(np.abs(err)).round(1))
    print("against the dataset's own 3-D finite-element result:", np.nanmedian(np.abs(e2), 0).round(1))
    np.savez_compressed(ROOT / "data/processed/dvtd_area_functions.npz", **out)
