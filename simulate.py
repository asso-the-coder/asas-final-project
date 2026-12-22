"""Vocal Tract Simulator.

  python simulate.py                       open the simulator in the browser
  python simulate.py song.wav              analyze a recording and save the result as a web page
  python simulate.py song.wav --from 3 --to 9 --out results/simulator/song.html
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", nargs="?", help="audio or video file; leave out to open the simulator")
    ap.add_argument("--speaker", default="male", help="male (any singer, default) or t2 (overtone singer with MRI)")
    ap.add_argument("--from", dest="start", type=float, help="start time in seconds")
    ap.add_argument("--to", dest="end", type=float, help="end time in seconds")
    ap.add_argument("--size", type=float, help="tract size relative to the adult male model (default: estimated)")
    ap.add_argument("--mri", action="store_true", help="also show the MRI images of a Bergevin et al. movie")
    ap.add_argument("--title", help="title shown in the viewer")
    ap.add_argument("--out", help="output page (default: results/simulator/<name>.html)")
    ap.add_argument("--port", type=int, default=8737)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not a.recording:
        from asas.simulator.server import serve
        return serve(a.port, not a.no_browser)
    from asas.simulator import pipeline
    last = [""]

    def tell(q, msg):
        line = f"{100 * q:3.0f}%  {msg}"
        if line != last[0]:
            print("\r" + line.ljust(70), end="", flush=True); last[0] = line

    try:
        data, r, v = pipeline.analyze_file(a.recording, a.speaker, a.start, a.end, a.title, a.mri, tell, a.size)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"\n{e}")
    out = a.out or pathlib.Path("results/simulator") / (pathlib.Path(a.recording).stem + ".html")
    out = pipeline.save_page(data, out)
    print(f"\nVoice in {100 * r.voiced.mean():.0f}% of the recording, tract size {r.speaker.scale:.2f}. Open {out}")
    if not a.no_browser:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
