# Resources used for the Vocal Tract Simulator

Everything that went into the simulator, checked on Dec 23, 2026. Bibliographic data were checked with Crossref and DataCite. No paid service, account or personal data was used by the software or its build scripts.

## Recordings and MRI

| Data | Used for | License | Where |
|---|---|---|---|
| Bergevin, *Overtone focusing in biphonic Tuvan throat singing* (2020), Dryad, doi [10.5061/dryad.cvdncjt14](https://doi.org/10.5061/dryad.cvdncjt14). MRI movies `DynamicRun1S` to `3S` and studio recordings of singers T1 to T4 | T2's head, calibration (run 1), MRI test (runs 2, 3), overtone examples | CC0 | `data/raw/bergevin2020/`. Download in a browser; Dryad refuses scripts |
| Birkholz et al., *Dresden Vocal Tract Dataset* (2020), doi [10.6084/m9.figshare.11897187](https://doi.org/10.6084/m9.figshare.11897187). 3-D MRI airway shapes of 2 speakers, their recordings, and sound measured in 3-D prints | General head, area rule, prior, check of the tube model, vowel test | CC0 | `data/raw/dvtd/`, taken from the authors' site <https://www.vocaltractlab.de/dvtd.zip> |
| Wilkins, Seetharaman, Wahl & Pardo, *VocalSet: A Singing Voice Dataset* (2018), doi [10.5281/zenodo.1193957](https://doi.org/10.5281/zenodo.1193957); copy by S. Donaher, doi [10.5281/zenodo.10200775](https://doi.org/10.5281/zenodo.10200775) | Opera and vowel examples (baritone m1), extra checks (m4, soprano f1, vocal fry) | CC BY 4.0: **name the authors if you show these clips** | `data/raw/vocalset/` |

Files in `results/simulator/`: 1 and 2 contain Bergevin data; 3 to 6 contain VocalSet clips `m1_long_straight_a`, `_i`, `_u` and `m1_caro_vibrato`.

## Papers

| Paper | What we took from it |
|---|---|
| Bergevin, Narayan, Williams, Mhatre, Steeves, Bernstein & Story (2020), *eLife* 9:e50476, doi 10.7554/eLife.50476 | How sygyt works (F2 and F3 merge), MRI timing (27.75 s per movie), values to compare with |
| Birkholz, Kürbis, Stone, Häsner, Blandin & Fleischer (2020), *Scientific Data* 7:255, doi 10.1038/s41597-020-00597-w | Description of the Dresden data |
| Sondhi & Schroeter (1987), *IEEE Trans. ASSP* 35(7):955-967, doi 10.1109/TASSP.1987.1165240 | Lossy tube sections (chain matrices) |
| Flanagan (1972), *Speech Analysis, Synthesis and Perception*, 2nd ed., Springer | Loss and radiation formulas |
| Mermelstein (1973), *JASA* 53(4):1070-1082, doi 10.1121/1.1913427 | Idea of a movable side-view model |
| Atal, Chang, Mathews & Tukey (1978), *JASA* 63(5):1535-1555, doi 10.1121/1.381848 | Idea of searching a table of shapes; many shapes give the same sound |
| Dang, Honda & Suzuki (1994), *JASA* 96(4):2088-2100, doi 10.1121/1.410150 | Nose with sinus. Our nose areas are round numbers of similar size, **not** their table |
| Dang & Honda (1997), *JASA* 101(1):456-465, doi 10.1121/1.417990 | Piriform fossae as side branches |
| Bailly, Henrich & Pelorson (2010), *JASA* 127(5):3212-3222, doi 10.1121/1.3365220 | Period doubling by the false vocal folds |
| Lindestad, Södersten, Merker & Granqvist (2001), *J. Voice* 15(1):78-85, doi 10.1016/S0892-1997(01)00008-X | Background only: throat singing filmed at high speed |
| Sundberg, Lindblom & Hefele (2023; online 2021), *Logoped. Phoniatr. Vocol.* 48(2):75-87, doi 10.1080/14015439.2021.1998607 | Background on overtone singing |
| Wakita (1973), *IEEE Trans. Audio Electroacoust.* 21(5):417-427, doi 10.1109/TAU.1973.1162506 | The LPC route we compare against |
| Story, Titze & Hoffman (1996), *JASA* 100(1):537-554, doi 10.1121/1.415960 | Background only; its area tables were not used |

Only the eLife and Scientific Data papers were read in full text (both open access). For the others we checked the bibliographic data but did not read the full paper this time; formulas and ideas from them are standard textbook knowledge.

## Software

- Python 3.12 with NumPy, SciPy, Matplotlib, SoundFile and Pillow; FFmpeg for video and compressed audio.
- [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) (MIT) gave the idea of a cutaway head. No code was copied.
- Looked at, not used: VocalTractLab (GPL), [vocal-tract-grad](https://github.com/davidmarttila/vocal-tract-grad).
- The code was written with Claude Code.

## What was done, in order (night of Dec 22 to 23, 2026)

1. Collected the data above and checked file sizes or checksums.
2. Wrote the tube model and compared it with sound measured in 29 printed tracts (1.8 % median error).
3. Traced two heads from MRI and fitted the 14 settings to 29 vowels.
4. Wrote the search from sound to shape. First try on MRI run 1: right sound, wrong shape. Added a tongue seal, typical settings that move together, and calibration on run 1.
5. Aligned picture and sound with the scanner's own hum, because the movie pictures lag and drift by up to about 0.4 s.
6. Froze singer T2, then tested runs 2 and 3: 2.8 and 2.9 mm. Later we saw that the pitch tracker sometimes followed the scanner's hum. With the hum removed, and nothing else changed for T2: 2.7 and 2.5 mm. So these last numbers come from a second look at runs 2 and 3, not a first one.
7. The general head did badly on unseen speakers (shape correlation 0.54). The preference for typical shapes was too strong. New weights were chosen **on the same 29 vowels**, so 0.66 may be slightly optimistic.
8. Built the viewer, the local server, export, figures, video and tests.

Choices that are ours, not from the literature: 45.7 pixels per cm for the MRI (from anatomy; the paper's field of view suggests 54.8), the face and nose outlines, and all weights of the search.
