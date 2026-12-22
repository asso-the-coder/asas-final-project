"""Slide figure and audio: singer T2 (Bergevin et al. 2020, CC0) next to our one-tube model."""
import matplotlib
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, spectrogram

import overtone_model as om

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLIP = om.ROOT / "data/raw/bergevin2020/SoundboothRecordings/SoundboothRecordings/T2_1shortB.wav"
NOTES = {9: (2.0, 3.5), 12: (4.2, 5.0)}      # overtone number: steady part of the clip, s
RED, BLUE = "#c0504d", "#1f4e79"
plt.rcParams.update({"font.size": 14})


def main():
    x, fs = sf.read(CLIP, always_2d=True)
    x = resample_poly(x.mean(1), 147, 320)   # 96 kHz -> 44.1 kHz
    x *= 0.8 / np.abs(x).max()
    fs = 44100
    A = {h: om.area(om.solve(h * om.F0)) for h in NOTES}
    y = om.synth([om.area(om.BASE), A[9], A[9], A[9], A[12]], 5.0)
    sf.write(om.ROOT / "results/audio/slide_A_real_singer_T2.wav", x, fs)
    sf.write(om.ROOT / "results/audio/slide_B_one_tube_model.wav", y, fs)

    fg, ax = plt.subplots(2, 2, figsize=(15, 8.4), constrained_layout=True)
    for a, s, name in ((ax[0, 0], x, "Real singer (T2)"), (ax[0, 1], y, "Our model: one tube, one source")):
        z = resample_poly(s, 100, 441)
        f, t, S = spectrogram(z, 10000, "hann", 1024, 896, 2048)
        d = 10 * np.log10(S + 1e-14)
        a.pcolormesh(t, f, d, vmin=d.max() - 60, vmax=d.max(), cmap="magma", rasterized=True)
        a.set(ylim=(0, 4000), xlim=(0, 5), xlabel="time (s)", ylabel="Hz", title=name)
        for h, tt in ((9, 2.7), (12, 4.55)):
            a.annotate(f"{h} × f0 = {h * 150} Hz", (tt, h * 150 + 40), (tt - 1.1, h * 150 + 500),
                       color="w", arrowprops=dict(color="w", arrowstyle="->"))
    for a, (h, (t0, t1)) in zip(ax[1], NOTES.items()):
        s = x[int(t0 * fs):int(t1 * fs)]
        f, _, S = spectrogram(s, fs, "hann", 8192, 6144, 16384)
        d = 10 * np.log10(S.mean(1))
        k = np.arange(1, 24)
        real = np.array([d[(f > (i - .3) * 150) & (f < (i + .3) * 150)].max() for i in k])
        d, real = d - real[h - 1], real - real[h - 1]
        fm, H = om.harmonics(A[h], fs)
        model = 20 * np.log10(np.abs(H[:23]))
        model -= model[h - 1]
        sel = (k * 150 >= 750) & (k * 150 <= 2500)
        print(f"{h} x f0: overtone over louder neighbor: real {-max(real[h-2], real[h]):.0f} dB, "
              f"model {-max(model[h-2], model[h]):.0f} dB; mean |difference| 750-2500 Hz "
              f"{np.abs(real - model)[sel].mean():.1f} dB, 2.5-3.5 kHz {np.abs(real - model)[k * 150 > 2500].mean():.1f} dB")
        a.plot(f, d, color=RED, lw=1, label="real singer")
        a.plot(fm[:23], model, "o-", color=BLUE, label="our model (each overtone)")
        a.set(xlim=(0, 3500), ylim=(-75, 12), xlabel="Hz", ylabel="dB re. sung overtone",
              title=f"{h} × f0 = {h * 150} Hz")
        a.legend(loc="lower left", fontsize=12)
    fg.savefig(om.ROOT / "results/figures/slide_real_vs_model.png", dpi=130)


if __name__ == "__main__":
    main()
