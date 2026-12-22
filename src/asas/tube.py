"""Frequency response of a concatenated-tube vocal tract (forward model).

Areas are listed from the glottis (index 0) to the lips. Units: cm, cm^2, s.
Each section is a cylinder; sections are chained with acoustic transfer
(ABCD) matrices. A small frequency-dependent loss keeps resonance peaks finite,
the glottis is an ideal volume-velocity source, and the lips radiate like a
piston in a baffle. Output is radiated pressure, i.e. j*omega*U_lips.
"""
import numpy as np

C = 35000.0  # speed of sound, cm/s
RHO = 1.14e-3  # air density, g/cm^3


def _attenuation(f, area):
    """Rough boundary-layer + wall loss (nepers/cm), tuned for ~50-100 Hz bandwidths."""
    r = np.sqrt(area / np.pi)
    visc = np.sqrt(np.pi * np.maximum(f, 1.0) * 0.15) * 1.4 / (r * C)
    return 3.5e-3 + 1.5 * visc


def tube_response(areas, section_len, f):
    """Complex transfer function P_rad / U_glottis at frequencies f (Hz)."""
    areas = np.asarray(areas, dtype=float)
    f = np.atleast_1d(np.asarray(f, dtype=float))
    w = 2 * np.pi * f
    k11 = np.ones_like(f, dtype=complex)
    k12 = np.zeros_like(f, dtype=complex)
    k21 = np.zeros_like(f, dtype=complex)
    k22 = np.ones_like(f, dtype=complex)
    for a in areas:  # glottis -> lips
        k = w / C - 1j * _attenuation(f, a)
        z = RHO * C / a
        cl, sl = np.cos(k * section_len), np.sin(k * section_len)
        m11, m12, m21, m22 = cl, 1j * z * sl, 1j * sl / z, cl
        k11, k12, k21, k22 = (k11 * m11 + k12 * m21, k11 * m12 + k12 * m22,
                              k21 * m11 + k22 * m21, k21 * m12 + k22 * m22)
    a_lip = areas[-1]
    rad = np.sqrt(a_lip / np.pi)
    ka = w / C * rad
    z_rad = RHO * C / a_lip * (0.5 * ka ** 2 + 1j * 8 * ka / (3 * np.pi))
    u_ratio = 1.0 / (k21 * z_rad + k22)  # U_lips / U_glottis
    return 1j * w * u_ratio


def glottal_source(f, f_corner=200.0):
    """Glottal-flow magnitude spectrum: flat, then -12 dB/octave above f_corner."""
    f = np.asarray(f, dtype=float)
    return 1.0 / (1.0 + (f / f_corner) ** 2)


def harmonic_levels(areas, section_len, f0, fmax=4000.0, f_corner=200.0):
    """Harmonic frequencies and levels (dB) of a periodic source through the tube."""
    h = np.arange(1, int(fmax // f0) + 1) * f0
    mag = np.abs(tube_response(areas, section_len, h)) * glottal_source(h, f_corner)
    return h, 20 * np.log10(mag)


def formants(areas, section_len, fmax=5000.0, df=2.0):
    """Peak frequencies of the tube's transfer-function magnitude."""
    f = np.arange(df, fmax, df)
    m = np.abs(tube_response(areas, section_len, f) / (1j * 2 * np.pi * f))
    i = np.where((m[1:-1] > m[:-2]) & (m[1:-1] > m[2:]))[0] + 1
    return f[i]


def impulse_response(areas, section_len, fs, n_fft=4096, f_corner=None):
    """Real impulse response of the tube (+ optional source tilt) for synthesis."""
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    f[0] = 1e-3
    H = tube_response(areas, section_len, f)
    if f_corner is not None:
        H = H * glottal_source(f, f_corner)
    H[0] = 0.0
    h = np.fft.irfft(H, n_fft)
    return h * np.hanning(2 * n_fft)[n_fft:]  # gentle fade of the tail
