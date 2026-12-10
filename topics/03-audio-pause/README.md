# Topic 3: "Audio Pause"

**Idea:** when a video is paused, the picture stays on screen. When audio is paused, the sound just stops. Can the sound keep going instead?

**Suggested approach:** sine + noise decomposition. Sustain the sinusoidal part and the stationary noise part, as if the sound were slowed down forever.

## Plan
- [ ] STFT analysis around the pause point
- [ ] Peak picking + partial tracking → sinusoidal model (freq, amp, phase)
- [ ] Residual → noise envelope (e.g. LPC or spectral envelope)
- [ ] Resynthesis: freeze parameters, run oscillators + shaped noise indefinitely
- [ ] Smooth handling of vibrato / transients at the pause point
- [ ] Real-time demo (pause button)
