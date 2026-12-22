"""The simulator as a local web app. It only listens on this computer."""
import io
import json
import pathlib
import tempfile
import threading
import traceback
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import pipeline, scene, synth
from .anatomy import HI, LO, NAMES, Speaker

ROOT = pathlib.Path(__file__).resolve().parents[3]
DEMOS = ROOT / "results" / "simulator"
PRESETS = json.loads(pathlib.Path(__file__).with_name("speakers").joinpath("presets.json").read_text(encoding="utf-8"))
SPEAKERS = [dict(name="male", label="Any singer (size fitted to the sound)"),
            dict(name="t2", label="Overtone singer T2 (calibrated with MRI)")]
MAX_UPLOAD = 300 * 2**20
JOBS, LOCK = {}, threading.Lock()


def run_job(jid, path, speaker, start, end, name):
    job = JOBS[jid]

    def tell(q, msg):
        job.update(progress=round(float(q), 3), message=msg)

    try:
        with LOCK:                                      # one analysis at a time
            data, _, _ = pipeline.analyze_file(path, speaker, start, end, title=name, progress=tell)
        job.update(result=data, done=True)
    except (ValueError, FileNotFoundError) as e:
        job.update(error=str(e).replace(pathlib.Path(path).name, name))
    except Exception as e:                              # keep the server alive and say what happened
        traceback.print_exc()
        job.update(error=f"The analysis stopped unexpectedly ({type(e).__name__}: {e}).")
    finally:
        pathlib.Path(path).unlink(missing_ok=True)


def settings(q):
    """Checked speaker and settings from a request."""
    name = q.get("speaker", "male")
    preset = next((p for p in PRESETS if p["name"] == q.get("preset")), None)
    if preset:
        name = preset["speaker"]
    if name not in [s["name"] for s in SPEAKERS]:
        raise ValueError("Unknown head model.")
    scale = q.get("scale") or (preset or {}).get("scale") or 1.0
    sp = Speaker.load(name, float(np.clip(float(scale), 0.6, 1.3)))
    p = q.get("p") or (preset or {}).get("p") or sp.mean
    p = np.array(p, float)
    if p.shape != (len(NAMES),) or not np.isfinite(p).all():
        raise ValueError(f"Expected {len(NAMES)} settings.")
    f0 = float(np.clip(float(q.get("f0") or 150), 50, 1000))
    alt = float(np.clip(float(q.get("alternate") or 1), 0.0, 1.0))
    return sp, np.clip(p, LO, HI), f0, alt


class Handler(BaseHTTPRequestHandler):
    server_version = "VocalTract"

    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """Refuse requests that other websites try to send here."""
        port = self.server.server_address[1]
        good = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in good and (origin is None or origin.split("//")[-1] in good)

    def handle_any(self, work):
        try:
            if not self.local():
                return self.reply({"error": "Only this computer may use the simulator."}, code=403)
            work(*self.split())
        except (ValueError, TypeError, KeyError) as e:
            self.reply({"error": str(e)}, code=400)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.reply({"error": f"{type(e).__name__}: {e}"}, code=500)

    def split(self):
        u = urllib.parse.urlsplit(self.path)
        return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

    def do_GET(self):
        self.handle_any(self.get)

    def do_POST(self):
        self.handle_any(self.post)

    def get(self, path, q):
        if path == "/":
            demos = [dict(file=f.name, label=f.stem.replace("_", " ")) for f in sorted(DEMOS.glob("*.html"))]
            boot = dict(server=True, speakers=SPEAKERS, demos=demos, presets=[{k: p[k] for k in ("name", "label", "speaker")} for p in PRESETS])
            return self.reply(pipeline.page(boot).encode(), "text/html; charset=utf-8")
        if path.startswith("/demo/"):
            f = next((f for f in DEMOS.glob("*.html") if f.name == urllib.parse.unquote(path[6:])), None)
            if f:
                return self.reply(f.read_bytes(), "text/html; charset=utf-8")
        job = JOBS.get(q.get("id", ""))
        if path == "/api/job" and job:
            return self.reply({k: job.get(k) for k in ("progress", "message", "done", "error")})
        if path == "/api/result" and job and job.get("done"):
            return self.reply(job["result"])
        if path == "/api/export" and job and job.get("done"):
            return self.reply(pipeline.page({"data": job["result"]}).encode(), "text/html; charset=utf-8")
        self.reply({"error": "Not found."}, code=404)

    def post(self, path, q):
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            self.close_connection = True
            return self.reply({"error": "The file is larger than 300 MB."}, code=413)
        body = self.rfile.read(n)
        if path == "/api/analyze":
            if not body:
                raise ValueError("The file is empty.")
            name = pathlib.PurePath(q.get("name", "recording").replace("\\", "/")).name[:120]
            num = lambda k: float(q[k]) if q.get(k) else None
            speaker = q.get("speaker", "male")
            if speaker not in [s["name"] for s in SPEAKERS]:
                raise ValueError("Unknown head model.")
            start, end = num("from"), num("to")
            with tempfile.NamedTemporaryFile(delete=False, suffix=pathlib.PurePath(name).suffix[:8]) as f:
                f.write(body)
            jid = uuid.uuid4().hex
            for old in list(JOBS)[:-4]:                 # keep the last few results only
                if JOBS[old].get("done") or JOBS[old].get("error"):
                    del JOBS[old]
            JOBS[jid] = dict(progress=0, message="Listening to the recording")
            threading.Thread(target=run_job, args=(jid, f.name, speaker, start, end, name), daemon=True).start()
            return self.reply({"id": jid})
        q = json.loads(body or b"{}")
        if not isinstance(q, dict):
            raise ValueError("Expected settings.")
        sp, p, f0, alt = settings(q)
        if path == "/api/shape":
            F = scene.frames(sp, p, [1000.0])[0]["F"]
            fr = scene.frames(sp, p, [F[1] if len(F) > 1 else 1000.0])[0]
            fr.update(f0=f0, focus=F[1] if len(F) > 1 else 1000, err=0, alt=alt)
            return self.reply({"frame": fr, "speaker": scene.static(sp)})
        if path == "/api/sound":
            import soundfile as sf
            t = np.arange(0.01, 1.8, 0.02)
            x = synth.render(sp, t, np.full(len(t), f0), np.repeat(p[None], len(t), 0), 16000, alternate=alt, vibrato=0.006)
            b = io.BytesIO(); sf.write(b, x, 16000, format="WAV")
            return self.reply(b.getvalue(), "audio/wav")
        self.reply({"error": "Not found."}, code=404)


def serve(port=8737, open_browser=True):
    for k in range(20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port + k), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit("No free port found.")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Vocal Tract Simulator is running at {url}\nPress Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
