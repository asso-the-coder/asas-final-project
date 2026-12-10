# Topic 4: Animal acoustics

**Idea:** are additive and subtractive synthesis good ways to encode animal sounds?

**Suggested approach:** think about the physics and physiology of how each animal makes sound:
- **Insects** rub their wings or legs together (stridulation)
- **Birds**: some have two independently controlled sound sources (the syrinx has two sides)
- **Mammals**, especially primates, are anatomically similar to humans

Test how well the speech-processing techniques from the course handle each kind of animal sound.

## Plan
- [ ] Collect recordings (insect / bird / primate) into `data/raw/`
- [ ] Additive model (sinusoidal tracks) vs. subtractive model (source + LPC filter)
- [ ] Compare reconstruction quality and parameter count per class
- [ ] Discuss results in terms of each animal's sound production mechanism
