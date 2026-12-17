# CLAUDE.md: ASAS Final Project

Context and decisions for anyone (human or AI) working in this repo.

## Project
- Course: **Analysis and Synthesis of Audio Signals (ASAS)**, NTHU EE, Fall 2026 (Prof. Yi-Wen Liu).
- **Final presentation: Wed Dec 23, 2026, in class.** 20% of grade (10% presentation + 10% report). Groups of 2–3.
- **Chosen topic: Topic 1, vocal tract acoustics, applied to singing techniques.**
  - Professor's suggestion: start from linear prediction and Levinson-Durbin, infer the vocal-tract shape from the reflection coefficients, then build an interface for visualization or synthesis.
- Topics 2–4 folders in `topics/` are leftovers from setup and can be deleted.

## Singing techniques (3 cultures each, one sample per culture)

| # | Technique | Cultures | Presentation angle |
|---|-----------|----------|--------------------|
| 1 | Overtone singing | Mongolian khöömii, Xhosa umngqokolo, Tuvan sygyt (alternatives: Bashkir özläü, Altai kai) | **"The tract as a precision filter."** Success case: a sharp constriction moves with the whistled melody. Compare its placement across cultures. |
| 2 | Resonance strategies / singer's formant | Western opera, Bulgarian women's chest voice, Peking opera | **"Same voice, different tube."** Opera: lowered larynx + narrow epilarynx gives a peak around 3 kHz. Peking opera nasality is a built-in limitation (all-pole model has no nasal branch). |
| 3 | Yodeling (optional) | Alpine, Aka/BaAka (Central Africa), Hawaiian *ha'i* | **"The tract in motion."** Shape jumps at each register break. Best showcase for the animated viewer. Caveat: high falsetto hurts LPC. |
| 4 | False-vocal-fold / subharmonic | Tuvan kargyraa, Tibetan Gyuto chant, Sardinian *bassu* | **"Where the model breaks, and how we fixed it."** The source changes, not the tract. |

**Story arc: 1 → 2 → 4** (tract shapes sound → tract reshaped for a purpose → source changes instead). Add 3 between 2 and 4 only if time allows.

## Core method: inferring vocal-tract shape
- **Model:** the tract as N equal-length lossless tubes. At each joint, reflection coefficient **kᵢ = (Aᵢ₊₁ − Aᵢ)/(Aᵢ₊₁ + Aᵢ)**.
- **Key insight:** a lossless tube has an all-pole transfer function of order N, the same form as LPC. Each Levinson-Durbin step's k is one joint's reflection coefficient, so **Aᵢ₊₁/Aᵢ = (1 + kᵢ)/(1 − kᵢ)**. Method due to Wakita (1973). Verify the exact citation.

**Pipeline**
1. Resample to about 10 kHz. N = 2·L·fs/c, so L = 17.5 cm and c = 350 m/s give **10 sections of 1.75 cm**. The LPC order is a physical choice.
2. Pre-emphasis `y[n] = x[n] − 0.97·x[n−1]` to cancel glottal spectral slope and lip radiation. Without it the area plots are distorted.
3. Frame a stable portion (20–30 ms window).
4. Autocorrelation → Levinson-Durbin → k₁…k_N (`asas.lpc`).
5. k → relative areas (`asas.reflection_to_area`). Only ratios are known, so normalize.
6. Plot radius ∝ √A. Smooth across frames to animate (raw LPC areas on singing are jittery).

**Validation**
- Record /a/, /i/, /u/ first.
  - /a/: narrow pharynx, wide mouth. /i/: the opposite.
  - This also checks tube direction and **sign convention**, which differ between textbooks. Flip if /a/ and /i/ come out swapped.
  - Reference shapes: Story, Titze & Hoffman (1996), MRI area functions, *JASA*. Verify the citation.
- Resynthesize through a lattice filter and listen.
- LPC formants should match the spectrogram bands.

**Assumptions and where they fail**
| Assumption | Fails in |
|---|---|
| Lossless tube, fixed length | Opera (lowered larynx lengthens the tract) |
| All-pole, no nasal branch | Peking opera |
| Simple flat source | Kargyraa / false folds |
| Pitch low enough for LPC (below ~350 Hz) | Falsetto, yodel, sopranos |
| Unique shape | Never guaranteed: the result is one shape consistent with the sound, not a measurement |

## False vocal folds (technique 4)
- **Normal source:** the true vocal folds pulse at f0 into the tract.
- **Kargyraa-style singing:** the false (ventricular) folds just above also vibrate, typically closing once per **two** true-fold cycles. Every other pulse is damped, giving a subharmonic at f0/2 and an octave-lower pitch.
- **Why it breaks the model:**
  - LPC can't separate the source's shaping from the tract's, so the estimated shape is contaminated.
  - The false folds are a vibrating constriction *inside* the tube, so the lowest sections are least trustworthy.

**How far we model it**
1. **Detect (must):**
   - Subharmonics in the spectrogram.
   - **The LPC residual shows alternating strong and weak pulses** (period 2T). Very clear slide visual.
   - The pitch tracker may jump between f0 and f0/2.
2. **Source model (recommended):**
   - Excitation `1, α, 1, α, …` (α = 1 gives a normal voice, α < 1 a kargyraa-like one).
   - Fit α from the residual's pulse amplitudes.
   - Resynthesize with a *normal* tract to show the growl comes from the source alone.
3. **Stretch:** in a tube synthesizer, make the lowest section's area oscillate at f0/2.
4. **Mention only:** full aerodynamic two-fold models. Refs: Lindestad et al. 2001 (*J. Voice*, high-speed imaging of Mongolian throat singers); Bailly, Henrich & Pelorson 2010 (*JASA*, period-doubling phonation). Verify both citations.

## Visualization interface (the deliverable)
**Option A (chosen core):** our own browser viewer.
- Upload a wav or mp3. LPC runs in the browser.
- Animated tract synced to playback, plus a spectrogram with a moving cursor.
- Don't modify CHIMERA for this.

**CHIMERA-style cutaway head (level 2, centerpiece)**
- Idea: the back wall of the throat and the hard palate are nearly fixed; the tongue, jaw and lips move.
- Steps:
  1. Draw a fixed head outline with a curved centerline (vertical pharynx, about 90° bend, oral cavity to the lips).
  2. Spread the N sections along the centerline.
  3. Convert area to distance with **d = (A/α)^(1/β)**, inverting the A = α·d^β law that CHIMERA also uses.
  4. Draw the tongue surface at distance d from the fixed wall, joined with a spline.
- Show a straight-tube panel (rings, width ∝ √A) alongside, which displays the raw data exactly.
- **Color each joint by |k|** (how much sound reflects there). Overtone singing should light up one joint sharply.
- Label it an **estimated** tract.
  - Only 10 sections; the smooth curve is interpolated.
  - α, β and the outline are assumptions.
  - Lip rounding and larynx height (tract length) aren't captured.

**Fidelity levels:** 1 = straight tube (easy); 2 = bent tube in a head (medium, do this); 3 = full articulator fit via codebook inversion (stretch).

## CHIMERA notes (reference only)
- Repo: https://github.com/jamesondh/chimera-vocal-synth (MIT; Rust → WASM; Bun + Vite). App: https://chimera.audio
- Works **articulators → 2-D geometry → area function → FDTD airway → sound**. That's the forward direction; ours (sound → shape) is the inverse problem.
- Useful parts:
  - `crates/chimera/src/analysis/lpc.rs` (Levinson, formants).
  - An **epilarynx** articulator, relevant to the singer's formant and the false folds.
  - The engine reports area functions about 60 times a second.
- Fork ideas (not planned):
  - (B) inject our areas into the airway. Sound only; the head won't animate.
  - (C) codebook inversion: a grid of articulators → formants, nearest match per frame. Impressive but risky in the time available.
- Demo use: set CHIMERA's articulators by hand to match our estimated shapes, side by side with our viewer.

## Samples
- Prefer **solo, unaccompanied, close-miked** recordings: demo or teaching videos over concerts. Cut sustained 0.5–2 s segments.
- Starting points:
  - Smithsonian Folkways: Alash demo of xöömei, sygyt and kargyraa, each separately (best source).
  - Smithsonian Folkways: N. Sengedorj khöömei.
  - Umngqokolo:
    - Hard to find free. Try the CNRS sound archive (1983 field recording) or YouTube.
    - Dave Dargie's *Umngqokolo* CDs via ILAM, Rhodes University.
  - Gyuto: NPR 2009 feature; Smithsonian Folkways albums.
  - Bulgarian: *Le Mystère des Voix Bulgares*.
  - Singer's formant: voice-science comparison videos.
- Record in `data/raw/` (git-ignored): technique, culture, source URL, timestamps.

## Code
- `src/asas/`: `frame_signal`, `autocorrelation`, `levinson_durbin`, `lpc`, `reflection_to_area`.
  - Convention: A(z) = 1 + a₁z⁻¹ + …; `reflection_to_area` runs from the lips, index 0.
  - Check the direction and sign with the vowel test.
- Tests: `pytest` (checks against `scipy.linalg.solve_toeplitz` and a known AR process).
- **Next to build:**
  - Pre-emphasis and resampling helpers.
  - LPC residual helper.
  - `alternating_pulse_train(f0, alpha, fs, dur)`.
  - Lattice synthesis filter.
  - The browser viewer.

## Session log
- `SESSION_LOG.md` tracks progress per session. Read the latest entry at the start of a session.
- Before ending a session, add an entry at the top: date, what was done, decisions, next steps.
