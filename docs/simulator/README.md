# Vocal Tract Simulator

Give it a recording of one voice. It returns a moving side view of the head: vocal folds, throat, tongue, soft palate, nose, teeth and lips, set so that the simulated tract makes nearly the same sound.

Everything runs on your own computer, in Python. Nothing is uploaded.

## Start

```bash
pip install -r requirements.txt
python simulate.py
```

The browser opens. Choose a recording (wav, flac, ogg, mp3; other formats need [ffmpeg](https://ffmpeg.org)). The first run builds a library of about 34,000 tract shapes, which takes a minute or two. Later runs reuse it.

| I want to | Do this |
|---|---|
| See a finished example | Open a file in `results/simulator/` in any browser. No Python needed. |
| Analyze part of a file | Set "From" and "To" before choosing the recording (90 s at most) |
| Send a result to someone | **Save as one file**: a single page with sound and pictures inside |
| Get the numbers | **Data (CSV)**: pitch, resonances, 14 settings and the airway width for every 40 ms |
| Shape a tract by hand | **Explore** tab: move the sliders, press Play |
| Work without the browser | `python simulate.py song.wav --from 3 --to 9` |
| Compare with the MRI movies | `python simulate.py DynamicRun2S.mov --speaker t2 --mri` |

Use a solo voice without instruments or strong echo. Results are best below about 330 Hz.

From Python:

```python
from asas.simulator import audio, inversion
voice = audio.analyze(audio.load("song.wav"))
result = inversion.invert(voice)          # result.p: settings, result.gap: airway width [cm]
```

## How it works

1. **Listen** (`audio.py`): find the pitch, then read the level of every harmonic up to 4.5 kHz.
2. **Head model** (`anatomy.py`): 14 settings (jaw, tongue, lips, larynx, soft palate and so on) move a head traced from MRI. Distances between tongue and wall become tube areas with `area = a * gap^b`, where a and b come from 3-D MRI of 29 vowels.
3. **Tube acoustics** (`acoustics.py`): a chain of about 50 short tubes with friction, heat and wall losses, sound radiation at the lips, and side branches for the nose and the small pockets beside the larynx.
4. **Search** (`inversion.py`): compare each moment with the shape library, choose the smoothest path through the good matches, then fine-tune. Shapes that are common in MRI data are preferred. The orange band in the viewer is the remaining uncertainty.
5. **Show** (`scene.py`, `web/index.html`, `server.py`) and **play back** (`synth.py`).

Why not just LPC? LPC finds the resonances, but on our test tubes its area profile matched the true one poorly (correlation -0.33 to 0.65, see `SESSION_LOG.md`, Session 3). Here the shape is limited to what a head can do.

## How accurate is it?

| Test | Result |
|---|---|
| Tube model against sound measured in 29 3-D printed vocal tracts | median resonance error **1.8 %** (F1 to F4) |
| Recovering a tract from the model's own sound (4 vowels, 3 overtone postures) | tongue within 0.3 to 2.3 mm |
| **Overtone singer T2, MRI runs 2 and 3** (never used for tuning) | tongue contour off by **2.7 and 2.5 mm**; motion at the uvula correlates **0.81 and 0.78** |
| Two speakers whose shapes were left out, 29 vowels | tract length within 1.2 cm; shape correlation **0.66** (0.31 for one fixed average shape), areas off by a factor of 2 |

How to read the MRI result:

- The singer's head and usual posture were learned from MRI run 1. The estimates for runs 2 and 3 use only their sound.
- Simpler guesses give 3.8 and 3.6 mm (neutral tongue) or 3.6 and 3.4 mm (the average shape of run 1).
- A straight line from whistle pitch to tongue position, also learned from run 1, gives 2.4 and 2.5 mm. That is as good as the simulator or slightly **better**. It only works for this singer and this technique, and it says nothing about why.
- These are the numbers after one bug fix. In the first test the scanner's hum (217 Hz) was sometimes mistaken for the voice, and the errors were 2.8 and 2.9 mm (correlations 0.80 and 0.73). Nothing else was changed after seeing runs 2 and 3.
- The front of the mouth is not compared: a dental implant hides it in the MRI. Under the hard palate the tongue barely moves, and there the estimate is no better than a fixed shape.
- The orange band is too narrow: 2 SD should contain 95 % of the measured points, but contains 72 %.

## Limits

- **The answer is not unique.** Even with perfect sound computed from an MRI-measured tube, the recovered areas are off by a factor of about 2 (shape correlation 0.74, against 0.66 for real voices). Say "a tract that fits the sound", not "the tract".
- Good for /a/, /e/, /i/ (correlation up to 0.96 on unseen speakers). Weak for rounded back vowels such as /o/ and /u/, and for one of the two speakers' /a/ (0.30).
- High voices (sopranos, falsetto, yodel tops) have few harmonics, so the shape is a rough guess. The viewer says so above 330 Hz.
- Nose opening is detected but underestimated: 0.8 comes back as about 0.6 in our own synthetic tests. It was not tested on real nasal singing, for example Peking opera.
- Every second pulse being weaker (as with false vocal folds) is measured correctly between about 0.4 and 0.8 in synthetic sound. It was not tested on real kargyraa. Below about 0.3 it is missed.
- The nose, teeth, face outline and epiglottis are drawn from typical anatomy, not estimated.

## Rebuild the results

The raw data are not in git. Put them in `data/raw/` as listed in [RESOURCES.md](RESOURCES.md), then:

```bash
python scripts/dvtd_area_functions.py    # MRI meshes to tube areas; checks the tube model
python scripts/fit_mri_vowels.py         # typical settings of the general head
python scripts/calibrate_singer.py       # singer T2, MRI run 1 only
python scripts/draw_faces.py             # face, nose and neck outlines
python scripts/validate_mri.py           # estimates against MRI
python scripts/validate_vowels.py        # unseen speakers
python scripts/build_presets.py          # starting shapes of the Explore tab
python scripts/make_comparison.py        # figures and video
pytest
```
