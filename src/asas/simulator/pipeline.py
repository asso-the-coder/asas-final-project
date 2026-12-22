"""One call from a file to a viewer-ready result, and saving it as a single web page."""
import json
import pathlib

import numpy as np

from . import audio, inversion, scene, synth
from .anatomy import Speaker

WEB = pathlib.Path(__file__).with_name("web") / "index.html"
LIMIT = 90.0            # longest stretch analyzed at once [s]


def cut(x, fs, start=None, end=None):
    """Checked time range of a signal."""
    dur = len(x) / fs
    a, b = start or 0.0, dur if end is None else min(end, dur)
    if a < 0 or a >= dur:
        raise ValueError(f"The start time must be between 0 and {dur:.1f} s.")
    if b - a < 0.1:
        raise ValueError("The end time must be later than the start time.")
    if b - a > LIMIT:
        raise ValueError(f"Please choose at most {LIMIT:.0f} s (this selection has {b - a:.0f} s).")
    return x[int(a * fs): int(b * fs)]


def analyze_file(path, speaker="male", start=None, end=None, title=None, with_mri=False, progress=None, scale=None):
    """Returns (viewer data, inversion result, voice)."""
    path = pathlib.Path(path)
    x = cut(audio.load(path), audio.FS, start, end)
    scan = None
    if with_mri:
        from . import mri
        if start or end:
            raise ValueError("MRI comparison needs the whole movie; leave the time range empty.")
        scan = mri.scan_interval(x, audio.FS)
    voice = audio.analyze(x, noise=None if scan is None else mri.hum_only(x, audio.FS, scan))
    if isinstance(speaker, str) and speaker != "male":
        speaker = Speaker.load(speaker, scale or 1.0)
    result = inversion.invert(voice, speaker, scale=scale, progress=progress)
    sp, k = result.speaker, result.voiced
    level = np.array([20 * np.log10(np.sqrt(np.sum(10 ** (l / 10))) + 1e-9) for l in voice.level])
    # match the loudness of the recording frame by frame
    raw = np.zeros(len(level))
    raw[k] = [10 * np.log10(np.sum(10 ** ((inversion._db(h) + inversion.source_db(f) + inversion.Frame(f, 0, 0, np.stack(
        [0 * f, np.log2(f / 1000), np.log2(f / 1000) ** 2 - 1], 1)).B @ c) / 10))) for h, f, c in
        ((sp.response(result.p[i], voice.freqs[i])[0], voice.freqs[i], result.nuisance[i]) for i in np.flatnonzero(k))]
    again = synth.render(sp, voice.t, np.where(k, voice.f0, 0), np.nan_to_num(result.p), audio.FS, result.nuisance, level - raw)
    movie = None
    if with_mri:
        ref = None
        first = path.with_name("DynamicRun1S.mov")
        if path.name != first.name and first.is_file():
            ref = mri.measure(first, sp)["mean"]
        movie = scene.movie_data(mri.measure(path, sp, ref, scan), sp)
    return scene.pack(result, voice, title or path.name, again, movie), result, voice


def page(boot):
    """The viewer with its data inside."""
    text = json.dumps(boot, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return WEB.read_text(encoding="utf-8").replace("/*BOOT*/null/*END*/", text)


def save_page(data, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page({"data": data}), encoding="utf-8")
    return path
