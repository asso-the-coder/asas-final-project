"""Sound -> shape -> sound, bad input, the saved page and the local server.

The first run builds the shape libraries (about a minute); later runs reuse them."""
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from asas.simulator import audio, inversion, pipeline, server, synth
from asas.simulator.anatomy import NAMES, Speaker

FS = audio.FS
F = np.arange(100.0, 4500, 5)


def preset(name):
    return next(p for p in server.PRESETS if p["name"] == name)


def sing(name, f0=130.0, dur=0.6, **kw):
    q = preset(name); sp = Speaker.load(q["speaker"]); t = np.arange(0.02, dur, 0.04)
    p = np.repeat([q["p"]], len(t), 0)
    return sp, np.array(q["p"]), synth.render(sp, t, np.full(len(t), f0), p, FS, **kw)


# ---- listening ---------------------------------------------------------------
@pytest.mark.parametrize("f0", [85.0, 150.0, 262.0, 420.0])
def test_pitch_is_found(f0):
    _, _, x = sing("01a", f0)
    v = audio.analyze(x)
    assert v.voiced.mean() > 0.7
    assert np.median(v.f0[v.voiced]) == pytest.approx(f0, rel=0.01)


def test_pitch_is_not_fooled_by_a_whistled_overtone():
    q = preset("sygyt1390")
    _, _, x = sing("sygyt1390", 160.0)
    v = audio.analyze(x)
    assert q["speaker"] == "t2" and np.median(v.f0[v.voiced]) == pytest.approx(160, rel=0.01)


def test_noise_and_silence_are_not_voice():
    with pytest.raises(ValueError, match="silent"):
        audio.analyze(np.zeros(FS))
    assert audio.analyze(0.1 * np.random.default_rng(0).standard_normal(FS)).voiced.mean() < 0.15


def test_a_known_hum_is_not_taken_for_the_voice():
    """As in the MRI movies: a scanner hum near 217 Hz runs before and under the singing."""
    _, _, x = sing("sygyt1390", 160.0, dur=1.6)
    t = np.arange(len(x) + FS) / FS
    hum = sum(0.05 * np.sin(2 * np.pi * 217.4 * k * t + k) for k in range(1, 12))
    y = hum + np.r_[np.zeros(FS), 0.6 * x]
    v = audio.analyze(y, noise=(0.1, 0.9))
    assert not v.voiced[v.t < 0.9].any()
    sung = v.f0[(v.t > 1.2) & (v.t < 2.4)]
    assert np.mean(np.abs(sung - 160) < 3) > 0.95


# ---- synthesis ---------------------------------------------------------------
def test_render_has_the_right_pitch_and_level():
    _, _, x = sing("01a", 200.0)
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / FS)
    on = np.max(S[(f > 390) & (f < 410)]); off = np.max(S[(f > 290) & (f < 310)])
    assert on > 30 * off and np.max(np.abs(x)) == pytest.approx(0.8, abs=0.01)


def test_false_folds_add_the_octave_below():
    def share(a):
        _, _, x = sing("01a", 200.0, alternate=a)
        S = np.abs(np.fft.rfft(x * np.hanning(len(x)))); f = np.fft.rfftfreq(len(x), 1 / FS)
        return np.max(S[(f > 290) & (f < 310)]) / np.max(S[(f > 390) & (f < 410)])
    assert share(1.0) < 0.03 < 0.1 < share(0.4)


# ---- inversion ---------------------------------------------------------------
@pytest.mark.parametrize("name", ["01a", "03i", "05u"])
def test_a_known_shape_is_recovered_from_its_own_sound(name):
    sp, p, x = sing(name)
    r = inversion.invert(audio.analyze(x), sp)
    q = np.nanmedian(r.p, 0)
    a, b = (20 * np.log10(np.abs(sp.response(s, F)[0])) for s in (p, q))
    heard = a - 6 * np.log2(F / 500) > (a - 6 * np.log2(F / 500)).max() - 45
    assert np.std((a - b)[heard]) < 3.0                          # dB: same resonances
    g, h = (sp.gaps(s)[0][0] for s in (p, q))
    assert np.sqrt(np.mean((g - h)[2:-4] ** 2)) < 0.35           # cm
    assert np.nanmedian(r.error) < 2.5


def test_uncertainty_and_unvoiced_frames():
    sp, p, x = sing("01a")
    r = inversion.invert(audio.analyze(np.r_[np.zeros(FS // 2), x]), sp)
    assert np.isnan(r.p[~r.voiced]).all() and np.isfinite(r.p[r.voiced]).all()
    assert (r.gap_sd[r.voiced] >= 0).all()


def test_an_open_nose_is_noticed():
    q = preset("01a"); sp = Speaker.load("male"); t = np.arange(0.02, 0.6, 0.04)

    def found(opening):
        p = np.array(q["p"]); p[NAMES.index("velum")] = opening
        x = synth.render(sp, t, np.full(len(t), 120.0), np.repeat(p[None], len(t), 0), FS)
        return np.nanmedian(inversion.invert(audio.analyze(x), sp).p[:, NAMES.index("velum")])
    assert found(0.0) < 0.15 and found(0.8) > 0.4


def test_weak_second_pulses_are_measured():
    def found(a):
        sp, _, x = sing("01a", 220.0, alternate=a)
        v = audio.analyze(x); r = inversion.invert(v, sp)
        return np.median(v.f0[v.voiced]), np.nanmedian(r.alternate)
    f, a = found(0.5)
    assert f == pytest.approx(110, rel=0.02) and a == pytest.approx(0.5, abs=0.12)     # pitch one octave down
    assert found(1.0)[1] == 1.0


# ---- bad input ---------------------------------------------------------------
def test_bad_input_is_explained(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        pipeline.analyze_file(tmp_path / "missing.wav")
    junk = tmp_path / "junk.mp3"; junk.write_bytes(b"not audio" * 50)
    with pytest.raises(ValueError):
        pipeline.analyze_file(junk)
    quiet = tmp_path / "quiet.wav"; sf.write(quiet, np.zeros(FS), FS)
    with pytest.raises(ValueError, match="silent"):
        pipeline.analyze_file(quiet)
    with pytest.raises(ValueError):
        pipeline.cut(np.zeros(FS), FS, 5.0, 6.0)
    with pytest.raises(ValueError):
        pipeline.cut(np.zeros(FS), FS, 0.5, 0.4)
    with pytest.raises(ValueError, match="at most"):
        pipeline.cut(np.zeros(200 * FS), FS)


# ---- page and server ----------------------------------------------------------
@pytest.fixture(scope="module")
def wav(tmp_path_factory):
    _, _, x = sing("01a", dur=0.5)
    f = tmp_path_factory.mktemp("clip") / "a.wav"
    sf.write(f, x, FS)
    return f


def test_page_contains_a_complete_result(wav, tmp_path):
    data, r, v = pipeline.analyze_file(wav, title="</script><b>x")
    assert len(data["frames"]) == r.voiced.sum() and len(data["index"]) == len(v.t)
    text = pipeline.save_page(data, tmp_path / "out" / "page.html").read_text(encoding="utf-8")
    body = text.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(body)["data"]["title"] == "</script><b>x"
    assert "http://" not in text.replace("http://www.w3.org", "") and "https://" not in text    # works offline


@pytest.fixture(scope="module")
def url():
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(url, body=None, headers={}):
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers), timeout=120) as r:
        return r.read()


def test_server_analyzes_an_upload(url, wav):
    assert b"Vocal Tract Simulator" in call(url + "/")
    jid = json.loads(call(url + "/api/analyze?name=a.wav&speaker=male", wav.read_bytes()))["id"]
    import time
    for _ in range(600):
        j = json.loads(call(f"{url}/api/job?id={jid}"))
        if j["done"] or j["error"]:
            break
        time.sleep(0.2)
    assert j["done"], j
    assert json.loads(call(f"{url}/api/result?id={jid}"))["frames"]
    assert b"Vocal Tract" in call(f"{url}/api/export?id={jid}")


def test_server_live_shape_and_sound(url):
    for p in server.PRESETS:
        r = json.loads(call(url + "/api/shape", json.dumps({"preset": p["name"]}).encode()))
        assert len(r["frame"]["area"]) == len(r["frame"]["len"]) and len(r["frame"]["F"]) >= 3
    b = call(url + "/api/sound", json.dumps({"preset": "03i", "f0": 220, "alternate": 0.5}).encode())
    x, fs = sf.read(io.BytesIO(b))
    assert fs == FS and np.max(np.abs(x)) > 0.5


@pytest.mark.parametrize("path, body, headers, code", [
    ("/api/shape", b'{"p": [1, 2]}', {}, 400), ("/api/shape", b"not json", {}, 400), ("/api/shape", b"[]", {}, 400),
    ("/api/shape", b'{"speaker": "../x"}', {}, 400), ("/api/analyze?name=x.wav", b"", {}, 400),
    ("/api/analyze?name=x.wav&from=abc", b"1", {}, 400), ("/nothing", None, {}, 404), ("/demo/..%2f..%2fREADME.md", None, {}, 404),
    ("/api/shape", b"{}", {"Origin": "http://example.com"}, 403), ("/", None, {"Host": "example.com"}, 403)])
def test_server_refuses_bad_requests(url, path, body, headers, code):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url + path, body, headers)
    assert e.value.code == code and json.loads(e.value.read())["error"]
