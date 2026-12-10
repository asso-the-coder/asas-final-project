# Topic 1: Vocal tract acoustics (modeling many tube sections)

**Suggested approach:** start from linear prediction and the Levinson-Durbin algorithm, infer the vocal-tract shape from the reflection coefficients, then build an interface for visualization or synthesis.

## Plan
- [ ] LPC analysis on voiced frames (`asas.lpc`)
- [ ] Reflection coefficients → lossless tube area ratios: `A[i+1]/A[i] = (1 - k_i) / (1 + k_i)` (sign depends on convention)
- [ ] Visualize the area function over time (vowels, diphthongs)
- [ ] Synthesis: lattice filter driven by a glottal pulse train
- [ ] Interactive interface (drag tube areas → hear the vowel)

## Resources
- https://www.chimera.audio/
- https://www.youtube.com/watch?v=dLOtqBOkvX0
