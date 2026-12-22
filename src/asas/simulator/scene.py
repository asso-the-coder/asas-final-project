"""Pack a speaker, an estimate and an optional MRI movie into plain data for the viewer."""
import base64
import io

import numpy as np

from . import acoustics as ac
from .anatomy import PARAMS
from .inversion import GRID, _db, source_db

SHOW = GRID[GRID <= 5000]
R2 = lambda a: np.round(np.asarray(a, float), 2).tolist()


def static(speaker):
    """Everything about the head that does not move."""
    return dict(name=speaker.name, scale=round(speaker.scale, 3), about=speaker.data.get("about", ""),
                wall=R2(speaker.wall), velum=R2(speaker.velum), hinge=R2(speaker.hinge),
                reach=round(float(np.hypot(*(speaker.floor[-1] - speaker.hinge))), 2),
                epiglottis=R2(np.array(speaker.data["epiglottis_tip"]) * speaker.scale),
                rays_o=R2(speaker.ray_o), rays_n=np.round(speaker.ray_n, 4).tolist(),
                profile={k: R2(v) for k, v in speaker.profile.items()}, freqs=SHOW.tolist(),
                source=np.round(source_db(SHOW), 1).tolist(),
                params=[dict(name=p[0], label=p[1], min=p[2], max=p[3], mean=round(float(m), 2), unit=p[6], help=p[7])
                        for p, m in zip(PARAMS, speaker.mean)])


def frames(speaker, p, focus, gap_sd=None):
    """Drawable frames for settings p (n, 14). focus: the frequency whose pressure is shown."""
    p = np.atleast_2d(p)
    area, length, br, ex = speaker.tube(p)
    sh = ex["shape"]
    H = _db(ac.tract_response(area, length, SHOW, br, glottis=(120.0, 0.012)))
    out = []
    _, P = ac.tract_response(area, length, np.asarray(focus, float)[:, None], br, glottis=(120.0, 0.012), field=True)
    P = np.abs(P[:, :, 0]); P /= P.max(1, keepdims=True)
    for i in range(len(p)):
        pk = [q for q in ac.peaks(SHOW, 10 ** (H[i] / 20), hi=4950, n=6)]
        out.append(dict(
            p=R2(p[i]), tongue=R2(sh["surface"][i]), front=len(sh["front"][i]), tip=len(sh["front"][i]) + sh["tongue"].shape[1] - 1,
            ul=R2(sh["upper_lip"][i]), ll=R2(sh["lower_lip"][i]), gap=R2(np.clip(ex["raw"][i], -1, 6)),
            area=R2(area[i]), len=np.round(np.broadcast_to(length, area.shape)[i], 3).tolist(), press=R2(P[i]),
            H=np.round(H[i], 1).tolist(), F=[round(float(q[0])) for q in pk],
            **({} if gap_sd is None else dict(sd=R2(np.minimum(np.nan_to_num(gap_sd[i]), 2))))))
    return out


def focus_harmonic(f, level):
    """The harmonic heard as the whistle: strongest between 0.9 and 2.4 kHz."""
    m = (f > 900) & (f < 2400)
    return float(f[m][np.argmax(level[m])]) if m.any() else float(f[np.argmax(level)])


def spectrogram(x, fs, width=1400, top=5000):
    """Spectrogram as an embedded JPEG (dB, light = quiet)."""
    from matplotlib import colormaps
    from PIL import Image
    n = 1024
    pad = np.pad(x, n // 2)
    i = np.linspace(0, len(x) - 1, min(width, max(200, len(x) // 80))).astype(int)
    S = np.abs(np.fft.rfft(pad[i[:, None] + np.arange(n)] * np.hanning(n), 2048, axis=1))[:, : int(top / fs * 2048)]
    d = 20 * np.log10(S.T[::-1] + 1e-6)
    d = np.clip((d - (np.percentile(d, 99.7) - 60)) / 60, 0, 1)
    b = io.BytesIO()
    Image.fromarray((colormaps["Blues"](d)[..., :3] * 255).astype("uint8")).save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def wav_uri(x, fs):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1, 1), fs, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(b.getvalue()).decode()


def pack(result, voice, title, resynth=None, movie=None):
    """The complete data of one analyzed recording."""
    sp, ok = result.speaker, np.flatnonzero(result.voiced)
    focus = [focus_harmonic(voice.freqs[i], voice.level[i]) for i in ok]
    fr = frames(sp, result.p[ok], focus, result.gap_sd[ok])
    for i, w, q in zip(ok, focus, fr):
        q.update(f0=round(float(voice.f0[i]), 1), focus=round(w), err=round(float(result.error[i]), 1),
                 y=np.round(voice.level[i], 1).tolist(), tone=np.round(result.nuisance[i], 2).tolist())
        q["alt"] = round(float(result.alternate[i]), 2)
    index = np.full(len(voice.t), -1); index[ok] = np.arange(len(ok))
    x = voice.x / (np.max(np.abs(voice.x)) + 1e-9) * 0.9
    d = dict(title=title, dur=round(len(x) / voice.fs, 3), hop=result.hop, t0=float(voice.t[0]), index=index.tolist(),
             speaker=static(sp), frames=fr, audio=wav_uri(x, voice.fs), spec=spectrogram(x, voice.fs), top=5000)
    if resynth is not None:
        d["resynth"] = wav_uri(resynth, voice.fs)
    if movie is not None:
        d["mri"] = movie
    return d


def movie_data(m, speaker, box=(0, 0, 640, 640), size=420):
    """MRI images and measured tongue gaps for side-by-side display."""
    from PIL import Image

    from .mri import ORIGIN, PX_PER_CM
    k = size / (box[2] - box[0])
    im = []
    for i in m["index"]:
        a = np.clip(m["frames"][i].astype(float) / 230, 0, 1) ** 0.65 * 255
        b = io.BytesIO()
        Image.fromarray(a.astype("uint8")).crop(box).resize((size, round((box[3] - box[1]) * k)), Image.LANCZOS).save(b, "JPEG", quality=72)
        im.append("data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode())
    q = m["pose"]
    return dict(images=im, span=R2(m["span"]), gap=[[None if not np.isfinite(v) else round(float(v), 2) for v in g] for g in m["gap"]],
                angle=float(q.angle), ox=float(ORIGIN[0] + q.dx - box[0]) * k, oy=float(ORIGIN[1] + q.dy - box[1]) * k,
                k=PX_PER_CM * k, w=size, h=round((box[3] - box[1]) * k), last_ray=35)
