# ASAS Final Project

Final project for **Analysis and Synthesis of Audio Signals (ASAS)**, Dept. of Electrical Engineering, National Tsing Hua University (Fall 2026).

## Candidate topics

| # | Topic | Core idea | Workspace |
|---|-------|-----------|-----------|
| 1 | Vocal tract acoustics | Linear prediction + Levinson-Durbin → reflection coefficients → vocal-tract area shape; visualization / synthesis interface | [`topics/01-vocal-tract-acoustics`](topics/01-vocal-tract-acoustics) |
| 2 | Implementing CELP | Implement the Schroeder & Atal (ICASSP 1985) code-excited linear prediction coder | [`topics/02-celp`](topics/02-celp) |
| 3 | "Audio Pause" | Sustain sound when paused using sine + noise decomposition (infinite time-stretch) | [`topics/03-audio-pause`](topics/03-audio-pause) |
| 4 | Animal acoustics | How well do additive/subtractive synthesis and speech techniques encode insect, bird or mammal sounds? | [`topics/04-animal-acoustics`](topics/04-animal-acoustics) |

> **Chosen topic:** _TBD_. Once decided, remove the unused topic folders.

## Repository layout

```
.
├── src/asas/          # Shared DSP code (framing, LPC / Levinson-Durbin, audio I/O)
├── topics/            # One workspace per candidate topic (code + notebooks)
├── notebooks/         # Cross-topic exploration notebooks
├── data/
│   ├── raw/           # Original recordings (git-ignored)
│   └── processed/     # Derived data (git-ignored)
├── results/
│   ├── figures/       # Plots for report / slides
│   └── audio/         # Synthesized output (git-ignored)
├── docs/
│   ├── proposal/      # Project proposal
│   ├── report/        # Final report (10%)
│   ├── presentation/  # Final presentation slides (10%)
│   └── references/    # Papers and links
└── tests/             # Unit tests for src/asas
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Schedule & grading

- Groups of 2–3 people (3 recommended); no individual projects
- Proposal: as early as possible
- **Final presentation: Wednesday, Dec 23, 2026 (in class)**
- Worth 20% of the course grade: 10% presentation + 10% final report

## Team

- _Name / student ID_
- _Name / student ID_
- _Name / student ID_
