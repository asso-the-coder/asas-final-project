"""A movable midsagittal head: articulator settings -> outlines -> area function.

Each speaker has a fixed frame (back of the throat, palate, upper teeth) traced from MRI.
Fourteen articulator settings move the soft parts. Fixed grid lines then measure the gap
between the frame and the tongue, and an MRI-calibrated rule turns gap into area.

Coordinates are cm in the midsagittal plane: x grows toward the back of the head, y up.
All functions take settings of shape (14,) or (batch, 14).
"""
import json
import pathlib

import numpy as np

from .acoustics import Branch, tract_response

# name, label, min, max, prior mean, prior sd, unit, what it does
PARAMS = [
    ("jaw", "Jaw opening", -0.6, 1.8, 0.6, 0.5, "cm", "lowers the lower teeth, lip and tongue"),
    ("body_x", "Tongue body back/front", -1.8, 1.8, 0.0, 0.65, "cm", "+ moves the tongue back"),
    ("body_y", "Tongue body height", -1.8, 1.4, -0.1, 0.65, "cm", "+ raises the tongue"),
    ("root", "Tongue root", -1.8, 1.8, 0.0, 0.7, "cm", "+ pushes the root into the throat"),
    ("uvular", "Back of tongue to uvula", -1.2, 1.5, 0.0, 0.45, "cm", "+ narrows the passage at the uvula"),
    ("dorsum", "Middle of tongue", -1.6, 1.3, 0.0, 0.5, "cm", "+ domes, - hollows the tongue"),
    ("tip_x", "Tongue tip back/front", -1.0, 2.4, 0.5, 0.7, "cm", "+ curls the tip back"),
    ("tip_y", "Tongue tip height", -1.4, 2.4, 0.0, 0.8, "cm", "+ lifts the tip to the ridge"),
    ("lips", "Lip opening", 0.1, 2.8, 1.3, 0.55, "cm", "gap between the lips"),
    ("protrusion", "Lip protrusion", -0.6, 1.8, 0.6, 0.5, "cm", "+ pushes the lips forward"),
    ("larynx", "Larynx height", -1.4, 1.4, 0.0, 0.5, "cm", "+ raises the larynx"),
    ("epilarynx", "Epilarynx width", 0.3, 1.5, 1.0, 0.25, "x", "width just above the vocal folds"),
    ("seal", "Tongue sides sealed", 0.0, 1.0, 0.1, 0.2, "", "1 = sides touch the teeth, leaving a round channel"),
    ("velum", "Velum opening (nose)", 0.0, 1.5, 0.0, 0.2, "cm2", "opens the passage to the nose"),
]
# prior mean and sd: rounded from fits of this model to 29 MRI vowels (scripts/fit_mri_vowels.py)
NAMES = [p[0] for p in PARAMS]
LO, HI, MEAN, SD = (np.array([p[i] for p in PARAMS], float) for i in (2, 3, 4, 5))
IX = {n: i for i, n in enumerate(NAMES)}

# area = a * gap^b along the tract (0 glottis, 1 lips), fitted to 29 MRI vowel shapes
# of the Dresden Vocal Tract Dataset by scripts/dvtd_area_functions.py
AREA_X = np.array([0.06, 0.21, 0.375, 0.525, 0.675, 0.825, 0.95])
AREA_A = np.array([1.38, 1.36, 1.07, 1.09, 1.70, 1.97, 2.14])
AREA_B = np.array([1.44, 1.69, 1.78, 1.43, 1.50, 1.51, 1.25])

# Nose: twelve 0.95 cm sections, velum to nostrils. Round numbers chosen by us to resemble the MRI
# areas of Dang, Honda & Suzuki (1994), not copied from their tables; one tube for both nostrils.
NOSE_AREA = np.array([1.0, 1.8, 2.6, 3.2, 3.4, 3.2, 2.8, 2.4, 2.0, 1.6, 1.2, 1.0])
NOSE_LEN = np.full(12, 0.95)
N_TONGUE = 48


def _resample(p, n):
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _smooth(p, k):
    if k < 2:
        return p
    k = int(k) // 2 * 2 + 1
    w = np.hanning(k + 2)[1:-1]; w /= w.sum()
    # reflect about the end points so that they stay put
    a, b = 2 * p[0] - p[k // 2:0:-1], 2 * p[-1] - p[-2:-k // 2 - 1:-1]
    q = np.vstack([a, p, b])
    return np.stack([np.convolve(q[:, i], w, "valid") for i in range(q.shape[1])], 1)


def _bump(s, c, w):
    return np.exp(-0.5 * ((s - c) / w) ** 2)


class Speaker:
    """Fixed frame, neutral tongue and measuring grid of one speaker."""

    def __init__(self, data, scale=1.0, sections=44):
        self.data, self.name, self.scale = data, data["name"], float(scale)
        g = lambda k: np.array(data[k], float) * self.scale
        self.wall = g("wall")                  # back of larynx .. palate .. upper incisor edge
        self.upper_lip = g("upper_lip")        # inner edge, bottom, front
        self.front = g("larynx_front")         # front of glottis .. epiglottis base
        self.tongue0 = _resample(_smooth(_resample(g("tongue"), 160), 9), N_TONGUE)
        self.floor = g("floor")                # under the tip .. lower incisor edge
        self.lower_lip = g("lower_lip")
        self.hinge = g("jaw_hinge")
        self.velum = g("velum")                # hinge point on the palate, tip of the uvula
        self.profile = {k: np.array(v, float) * self.scale for k, v in data.get("profile", {}).items()}
        self.epi_len = data.get("epilarynx_cm", 2.2) * self.scale
        self.sections = sections
        self.area_gain = np.array(data.get("area_gain", [1, 1, 1, 1]), float)
        self._grid()
        s = np.linspace(0, 1, N_TONGUE)
        pr = data.get("prior", {})
        self.mean = np.array([pr.get(n, (m, 0))[0] for n, m in zip(NAMES, MEAN)], float)
        self.sd = np.array([pr.get(n, (0, d))[1] for n, d in zip(NAMES, SD)], float)
        # how the settings vary together: from MRI fits when the file has them, else independent
        c = data.get("prior_cov")
        self.cov = np.diag(self.sd**2) if c is None else np.array(c, float)
        if c is not None:
            self.sd = np.sqrt(np.diag(self.cov))
        self.prec = np.linalg.inv(self.cov)
        lm = data.get("landmarks", {})
        r, u, d = lm.get("root", 0.17), lm.get("uvular", 0.42), lm.get("dorsum", 0.68)
        self.w_body = 0.15 + 0.85 * np.clip(s / 0.3, 0, 1) * (1 - 0.65 * np.clip((s - 0.7) / 0.3, 0, 1))
        self.w_jaw = 0.25 + 0.75 * s
        self.w_root, self.w_uv, self.w_do = _bump(s, r, 0.11), _bump(s, u, 0.10), _bump(s, d, 0.12)
        self.w_tip = np.clip((s - 0.74) / 0.26, 0, 1) ** 1.6
        t = np.gradient(self.tongue0, axis=0); t /= np.hypot(*t.T)[:, None]
        self.nrm = _smooth(np.stack([-t[:, 1], t[:, 0]], 1) * -1, 9)
        c = self.tongue0.mean(0)                # make normals point away from the tongue's middle
        if np.sum((self.tongue0 - c) * self.nrm) < 0:
            self.nrm = -self.nrm

    @classmethod
    def load(cls, name="male", scale=1.0, **kw):
        path = pathlib.Path(name)
        if path.suffix != ".json":
            path = pathlib.Path(__file__).with_name("speakers") / f"{name}.json"
        return cls(json.loads(path.read_text(encoding="utf-8")), scale, **kw)

    def _grid(self):
        """Rays from the fixed wall across the airway, from the epiglottis to the teeth."""
        w = _resample(self.wall, 400)
        ds = np.hypot(*np.diff(w, axis=0).T).mean()
        sm = _smooth(w, int(3.0 * self.scale / ds))
        t = np.gradient(sm, axis=0); t /= np.hypot(*t.T)[:, None]
        n = np.stack([t[:, 1], -t[:, 0]], 1)
        mid = self.tongue0.mean(0)
        if np.mean(np.sum((mid - w) * n, 1)) < 0:
            n = -n
        # turn steadily from the throat to the teeth (no crossing rays at the uvula or larynx)
        ang = np.unwrap(np.arctan2(n[:, 1], n[:, 0]))
        first = np.searchsorted(np.arange(400) * ds, self.epi_len)
        ang[:first] = ang[first]
        up = np.sign(ang[-40:].mean() - ang[first:first + 40].mean())
        lo = np.maximum.accumulate(ang * up); hi = np.minimum.accumulate((ang * up)[::-1])[::-1]
        ang = up * _smooth(((lo + hi) / 2)[:, None], int(3.0 * self.scale / ds))[:, 0]
        n = np.stack([np.cos(ang), np.sin(ang)], 1)
        # start the rays where the epilarynx tube ends
        s = np.arange(400) * ds
        keep = np.linspace(np.searchsorted(s, self.epi_len), 399, self.sections).round().astype(int)
        self.ray_o, self.ray_n = w[keep], n[keep]
        self.lip_len = 0.85 * abs(self.wall[-1, 0] - self.upper_lip[-1, 0])

    # ---- geometry -------------------------------------------------------------
    def shape(self, p):
        """Outlines for settings p (batch, 14): dict of (batch, points, 2) arrays."""
        p = np.atleast_2d(np.asarray(p, float))
        g = lambda k: p[:, IX[k], None]
        k = self.scale
        jaw = g("jaw") * k
        reach = np.hypot(*(self.floor[-1] - self.hinge))
        ang = jaw / reach                                       # rotation of the jaw

        def drop(pts, w=1.0):
            v = pts - self.hinge
            a = ang * w
            c, s = np.cos(a), np.sin(a)
            return np.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], -1) + self.hinge

        # opening rotates the front (x < hinge) downward
        T = drop(self.tongue0, self.w_jaw * 0.8)
        T = T + k * (g("body_x")[..., None] * self.w_body[:, None] * [1, 0]
                     + g("body_y")[..., None] * self.w_body[:, None] * [0, 1])
        T = T + k * ((g("root") * self.w_root + g("uvular") * self.w_uv + g("dorsum") * self.w_do)[..., None] * self.nrm)
        T = T + k * self.w_tip[:, None] * np.stack([g("tip_x"), g("tip_y")], -1)
        fl = drop(self.floor)
        tip = T[:, -1]
        # underside: from the tip back and down to the floor of the mouth
        a, b = tip, fl[:, 0]
        m = (a + b) / 2 + np.stack([np.full(len(p), 0.25 * k), 0.15 * (a[:, 1] - b[:, 1])], -1)
        q = np.linspace(0, 1, 7)[1:-1][None, :, None]
        under = (1 - q) ** 2 * a[:, None] + 2 * q * (1 - q) * m[:, None] + q**2 * b[:, None]
        ly = g("larynx") * k
        front = self.front + np.stack([0 * ly, ly], -1) * np.linspace(1, 0.35, len(self.front))[None, :, None]
        body = np.concatenate([front, T, under, fl], 1)
        out = g("protrusion") * k
        lift = np.array([0.0, 0.5, 1.0])[: len(self.upper_lip)]
        ul = self.upper_lip - np.stack([out * lift, 0 * out * lift], -1)
        ll0 = drop(self.lower_lip)
        gap = g("lips") * k
        # the lower lip follows the wanted opening
        edge = ul[:, 1:2, 1] - gap
        ll = ll0.copy()
        ll[..., 0] -= out * lift
        ll[..., 1] += edge - ll0[:, 1:2, 1]
        return dict(tongue=T, surface=body, front=front, upper_lip=ul, lower_lip=ll, floor=fl)

    def gaps(self, p):
        """(gap [cm], section midpoints) along the rays; gap has shape (batch, rays)."""
        sh = self.shape(p)
        S = sh["surface"]
        a, b = S[:, None, :-1], (S[:, 1:] - S[:, :-1])[:, None]
        o, n = self.ray_o[None, :, None], self.ray_n[None, :, None]
        den = n[..., 0] * b[..., 1] - n[..., 1] * b[..., 0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        r = a - o
        t = (r[..., 0] * b[..., 1] - r[..., 1] * b[..., 0]) / den
        q = (r[..., 0] * n[..., 1] - r[..., 1] * n[..., 0]) / den
        hit = (q >= -1e-6) & (q <= 1 + 1e-6) & (t > -2.5) & (t < 6.0 * self.scale)
        d = np.where(hit, t, np.inf).min(-1)
        return d, sh

    def tube(self, p, piriform=True):
        """Area function: (areas, lengths, branches, extras), glottis first."""
        p = np.atleast_2d(np.asarray(p, float))
        d, sh = self.gaps(p)
        miss = ~np.isfinite(d)
        if miss.any():                                          # ray left the mouth: use its neighbor
            for i in range(1, d.shape[1]):
                d[:, i] = np.where(miss[:, i], d[:, i - 1], d[:, i])
            d = np.where(np.isfinite(d), d, 1.0)
        k = self.scale
        gap = np.maximum(d, 0.0)
        mid = self.ray_o + self.ray_n * np.maximum(gap, 0.05)[..., None] / 2
        # section boundaries halfway between rays; lengths follow the airway's middle line
        smid = mid.copy()
        smid[:, 1:-1] = (mid[:, :-2] + 2 * mid[:, 1:-1] + mid[:, 2:]) / 4
        step = np.hypot(*np.moveaxis(np.diff(smid, axis=1), -1, 0))
        ln = np.concatenate([step[:, :1] / 2, (step[:, 1:] + step[:, :-1]) / 2, step[:, -1:] / 2], 1)

        n_epi, n_lip = 5, 3
        lar = p[:, IX["larynx"], None] * k
        ln[:, :6] = np.maximum(ln[:, :6] - lar * 0.5 / 6, 0.05)
        epi_l = np.maximum(self.epi_len - 0.5 * lar, 0.8 * k) / n_epi * np.ones((1, n_epi))
        w = p[:, IX["epilarynx"], None]
        epi_a = np.array([0.85, 1.15, 0.70, 0.65, 0.95]) * k**2 * w   # ventricle bulge, narrow outlet
        lips = np.maximum(p[:, IX["lips"], None] * k, 0.05)
        out = p[:, IX["protrusion"], None] * k
        lip_l = np.maximum(self.lip_len + out, 0.3) / n_lip * np.ones((1, n_lip))
        lip_a = AREA_A[-1] * lips ** AREA_B[-1] * np.exp(-0.35 * out) * np.linspace(1.1, 0.95, n_lip)

        L0 = self.epi_len + np.cumsum(ln.mean(0)) - ln.mean(0) / 2
        x = L0 / (L0[-1] + self.lip_len)
        A = np.interp(x, AREA_X, AREA_A) * k ** (2 - np.interp(x, AREA_X, AREA_B))
        wide = A * gap ** np.interp(x, AREA_X, AREA_B)
        wide = wide * np.interp(x, [0.25, 0.4, 0.55, 0.7], self.area_gain)   # this speaker's own widths
        # tongue sides against the teeth: the channel becomes round (as in sygyt singing)
        q = p[:, IX["seal"], None] * np.clip((x - 0.45) / 0.15, 0, 1)
        area = np.maximum((1 - q) * wide + q * np.minimum(np.pi / 4 * gap**2, wide), 0.03)
        area = np.concatenate([epi_a, area, lip_a], 1)
        length = np.concatenate([epi_l, ln, lip_l], 1)

        br = []
        if piriform:                                            # two pockets beside the larynx, lumped
            br.append(Branch(n_epi, np.array([1.4, 1.1, 0.6]) * k**2, np.full(3, 0.6 * k)))
        v = p[:, IX["velum"]]
        if np.any(v > 1e-3):
            br.append(Branch(n_epi + self.velum_ray, NOSE_AREA * k**2, NOSE_LEN * k, True, v,
                             (6, 550.0, 90.0, 6e-3)))           # maxillary sinuses as one resonator
        return area, length, br, dict(gap=gap, raw=d, mid=mid, shape=sh, n_epi=n_epi, n_lip=n_lip)

    @property
    def velum_ray(self):
        return int(np.argmin(np.hypot(*(self.ray_o - self.velum[0]).T)))

    def response(self, p, freqs, glottis=(120.0, 0.012), **kw):
        a, l, br, _ = self.tube(p)
        return tract_response(a, l, freqs, br, glottis=glottis, **kw)


def clip(p):
    return np.clip(p, LO, HI)
