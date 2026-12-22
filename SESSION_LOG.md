# Session Log

Progress per working session, newest first. Design details live in [CLAUDE.md](CLAUDE.md); this file records what happened and what comes next.

## Session 4: Wed Dec 23, 2026 (overnight)

**Goal:** a CHIMERA-like simulator that works backwards: recording in, moving vocal tract out, compared with real MRI.

**Done**
- `python simulate.py` opens the **Vocal Tract Simulator** (`src/asas/simulator/`): upload a recording and see vocal folds, throat, tongue, soft palate, nose, teeth and lips move with the sound. An Explore tab lets you shape a tract by hand and hear it. Finished pages in `results/simulator/` open without Python.
- For the talk or report: `results/figures/simulator_vs_mri.mp4`, `simulator_vs_mri.png`, `simulator_uvula.png`.
- 47 tests pass (`pytest`). Guide: `docs/simulator/README.md`. Data, papers, licenses and steps: `docs/simulator/RESOURCES.md`.

**Findings**
- The tube model predicts the resonances of 29 printed vocal tracts within 1.8 % (median).
- Overtone singer T2, two MRI runs that were not used for tuning: the tongue is off by 2.7 and 2.5 mm, against 3.6 and 3.4 mm for always guessing the singer's average shape. A straight line from whistle pitch does as well (2.4 and 2.5 mm), but only for this singer.
- The melody is made by the **back** of the tongue at the uvula and throat. The front stays almost still.
- Unseen speakers, vowels: shape correlation 0.66. Even perfect sound gives only 0.74, because different shapes can sound alike. Present results as "a tract that fits the sound".
- The scanner hums at 217 Hz, near a singing pitch. It has to be removed before pitch tracking.
- All four citations marked "verify" in `CLAUDE.md` exist as cited (checked with Crossref): Wakita 1973, Story et al. 1996, Lindestad et al. 2001, Bailly et al. 2010.

**Not tested on real recordings:** kargyraa or false-fold singing, nasal styles such as Peking opera, real yodeling.

**Next steps**
1. Decide what goes into the report and slides.
2. Teammates: run the simulator on the yodel and opera clips, and check the shapes against the limits in the guide.
3. Optional: record our own /a/, /i/, /u/.

## Session 3: Tue Dec 22, 2026

**Work split:** one member on overtone singing, the others on yodel and opera. False chord scream: nobody yet.

**Done**
- `scripts/overtone_model.py`: one tube + one source reproduces sygyt-style singing. F2 and F3 merge on the chosen harmonic (8-12 x f0), and that filter peak is about 20 dB above every other formant (paper: at least 15 dB). A normal vowel, or the same shape with the tongue tip opened, gives only 5-6 dB. Outputs in `results/`.
- `scripts/analyze_recording.py FILE.wav [start end]`: tracks f0, the strongest harmonic in 1-2.2 kHz, the nearest LPC formant and the paper's focus measure eR(1,2). Run on the Dryad singer clips (checksums verified): all three sygyt singers (T1-T3) have focused passages (24-100% of frames per clip), the non-sygyt control T4 has none. The eR > 0.10 threshold was chosen on these same clips, and our synthetic vowel sits just under it (0.09).
- `scripts/make_slide_assets.py`: singer T2 vs our model on the same notes (9 and 12 x 150 Hz). `slide_*` files in `results/` are for the talk.
- **Model vs singer:** same pitches, but the model is too sharp (overtone 21-22 dB over its neighbors, real 8-14 dB), and it misses T2's second focus at 3-3.5 kHz.
- On real voices LPC usually shows one merged peak, not two close poles, so an earlier "two formants within 200 Hz" test failed and was dropped.
- Dryad refuses scripted downloads (403); download in a browser into `data/raw/bergevin2020/`.
- Literature checked: Bergevin et al. 2020 (eLife 9:e50476, MRI + 1-D model, data CC0 on Dryad `10.5061/dryad.cvdncjt14`), Sundberg, Lindblom & Hefele 2023 (Logoped Phoniatr Vocol 48(2):75-87), Bailly et al. 2010 (JASA 127(5):3212-22; Sardinian bassu, not kargyraa).

**Findings**
- Two cavities in series are still one tube with a varying area, so no second tract or second source is needed.
- LPC recovers the merged formants but **not** the shape: log-area correlation with the true shape is -0.33 to 0.65, and neither sign convention wins on both test sounds. Use LPC for formants, and fit the shape with MRI-based constraints.
- `reflection_to_area`: the formula (+k) lists areas from the glottis, but its docstring says from the lips. Not changed yet.
- Our area functions are a reconstruction from positions and areas given in the eLife text, not the published MRI data.

**Next steps**
1. Overtone slides 2-5 with English speaker notes are in the shared deck, styled after Lecture 5. Still to do: insert audio A/B and the MRI video by hand, teammates' slides, rehearsal.

## Session 2: Fri Dec 18, 2026

**Done**
- Created this log and filled in Session 1 from its transcript and the git history.
- Added a note to `CLAUDE.md` to update this log every session.

**Next steps**
- No project work was done this session, so the Session 1 list below still stands. The presentation is 5 days away (Wed Dec 23).

## Session 1: Thu Dec 10, 2026

**Summary:** set up the repo, chose the topic, and planned the method and the viewer. The only code so far is the basic LPC library. No audio has been collected or analyzed.

**Done**
- **Repo:** built the folder structure from the professor's suggestion slides and pushed it to a public GitHub repo. The slides themselves are git-ignored.
- **Code (`src/asas/`):** framing, autocorrelation, Levinson-Durbin, LPC, and reflection coefficients → tube areas. All 3 tests passed. They don't cover `reflection_to_area`, whose direction and sign are still unchecked.
- **Templates:** proposal and report outlines (still empty).
- **Planning, recorded in `CLAUDE.md`:** technique list, inference pipeline, false-fold plan, viewer design, and sample sources.

**Decisions**
- Topic 1 (vocal tract acoustics) applied to singing techniques, with 3 cultures per technique.
- Story arc: overtone singing → singer's formant → false-vocal-fold singing. Yodeling only if time allows.
- Model false vocal folds as a change in the source (alternating pulses `1, α, 1, α, …`), not in the tract.
- Build our own browser viewer with a CHIMERA-style cutaway head. CHIMERA goes from shape to sound, the opposite of what we need, so we are not forking it.

**Next steps**
1. Add pre-emphasis and resampling helpers.
2. Record /a/, /i/, /u/ and check the tube direction and sign convention.
3. Collect the singing samples and note their sources. Umngqokolo is the hardest to find, and the links found so far have not been listened to.
4. Run the analysis on each sample and make the area plots.
5. Build the browser viewer: straight tube first, then the cutaway head.
6. Add the LPC residual helper and alternating pulse train for the false-fold section, then the lattice synthesis filter.
7. Verify the four citations in `CLAUDE.md` (all from memory).
8. Write the slides and report, and fill in the proposal.
9. Clean up: the README still says the topic is TBD and has no team names; delete the `topics/` folders for topics 2–4.
