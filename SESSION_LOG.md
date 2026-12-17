# Session Log

Progress per working session, newest first. Design details live in [CLAUDE.md](CLAUDE.md); this file records what happened and what comes next.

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
