# Topic 2: Implementing CELP

**Suggested approach:** read the paper below and implement its signal-processing flow (analysis-by-synthesis with a stochastic codebook).

> M. R. Schroeder and B. S. Atal, "Code-excited linear prediction (CELP): High-quality speech at very low bit rates," *Proc. IEEE ICASSP*, pp. 937–940, 1985.

## Plan
- [ ] Short-term predictor: LPC per frame (`asas.lpc`)
- [ ] Long-term (pitch) predictor: delay + gain search
- [ ] Gaussian stochastic codebook (e.g. 1024 × 40-sample vectors)
- [ ] Perceptual weighting filter `W(z) = A(z) / A(z/γ)`
- [ ] Analysis-by-synthesis search: minimize weighted error
- [ ] Decoder + evaluation (SNR / segmental SNR, listening tests)
