# Session Log

Progress per working session, newest first. Design details live in [CLAUDE.md](CLAUDE.md); this file records what happened and what comes next.

## Session 4: Wed Dec 23, 2026 (presentation day, Q&A prep)

**Done**
- Q&A prep only; no code or figures changed.
- Why not more LPC sections: section length = c/(2·fs), so 10 kHz gives 1.75 cm and 10 sections make one 17.5 cm tract. Raising only the order models a longer tube; finer sections need a higher fs, where the plane-wave model fails (above roughly 4-5 kHz).
- `opera_2b` shows 11 areas because 10 reflection coefficients are 10 joints; one end area is the reference/termination.
- Orchestra vs 3 kHz: its energy falls off naturally with frequency (peak around 500 Hz); the singer's formant uses that gap.

**Next steps**
- Verify the orchestra spectrum figures (from memory, Sundberg), along with the Sundberg 1974 and Wakita 1973 citations.

## Session 3: Wed Dec 23, 2026 (presentation day)

**Done**
- Plan: 7 min talk = 30 s intro, 2 min each for overtone (teammate), opera (this part) and yodeling (teammate), 30 s outro; maybe one slide on false-fold scream.
- Opera / singer's-formant analysis, mirroring the teammate's 4 overtone slides: `scripts/opera_analysis.py` → `results/figures/opera_*.png`, `results/audio/*.mp3`, numbers in `results/opera_numbers.txt`.
- Data: VocalSet male2 (CC BY 4.0) and the Jingju a cappella dataset part 3 (CC BY-NC 4.0), fetched file-by-file from Zenodo; see `data/raw/SOURCES.md`.
- New code: `asas/tube.py` (chain-matrix tube model + synthesis), `asas/preprocess.py` (pre-emphasis, resample). Tests: 5 pass.
- **Fixed the sign in `reflection_to_area`**: checked against a known /a/ tube; the old sign inverted the tube.

**Decisions**
- Jingju (laosheng) is the contrast case: a weaker 2-4 kHz band and no epilarynx cluster.
- The operatic tube is schematic (Sundberg-style epilarynx ≤ 1/6 of the pharynx, larynx 2 cm lower), not measured.

- Later fixes: arrows now point at the measured peak (real 2.55 kHz, model 2.8 kHz); the slide-2 spectrogram follows the A/B demo order; added `opera_3b_control.png`.
- **Slide numbers use one common reference for all tubes: +11 dB (operatic vs normal), −12 dB (widening only the epilarynx removes the whole boost).** The earlier +13/−6 measured each tube against its own loudest harmonic.
- The multi-tube model and Levinson-Durbin are in Lecture 5 (audio-dsp repo, hw5/materials). Lecture 5 also cites Peng, Li & Liu 2015 (ARMA, nasal tract), now used for the Jingju limitation.
- Presentation audio: `docs/presentation/opera_audio/` (with CREDITS.md).

**Next steps**
- Verify Sundberg 1974 and Wakita 1973 (from memory). The dataset citations, Kelly & Lochbaum 1962 and Peng et al. 2015 are confirmed.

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
