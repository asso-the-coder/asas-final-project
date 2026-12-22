"""Checks of the tube acoustics against closed-form results."""
import numpy as np

from asas.simulator import acoustics as ac

F = np.arange(20.0, 6000.0, 5.0)


def test_uniform_tube_has_odd_quarter_wave_resonances():
    n, L = 40, 17.5
    area = np.full(n, 5.0)
    h = ac.tract_response(area, np.full(n, L / n), F, walls="rigid")
    end = 8 / (3 * np.pi) * np.sqrt(5.0 / np.pi)          # end correction of the opening
    expect = (2 * np.arange(1, 6) - 1) * ac.C / (4 * (L + end))
    got = np.array([p[0] for p in ac.peaks(F, h, n=5)])
    assert np.allclose(got, expect, rtol=0.02)


def test_result_does_not_depend_on_how_finely_the_tube_is_cut():
    a = ac.tract_response(np.repeat([1.0, 6.0], 1), np.repeat(8.75, 2), F)
    b = ac.tract_response(np.repeat([1.0, 6.0], 25), np.full(50, 0.35), F)
    assert np.max(np.abs(20 * np.log10(np.abs(a / b)))) < 0.05


def test_two_tube_model_matches_the_textbook_equation():
    a1, a2, l1, l2 = 1.0, 7.0, 9.0, 8.0                   # /a/-like: narrow back, wide front
    h = ac.tract_response([a1, a2], [l1, l2], F, walls="rigid")
    l2e = l2 + 8 / (3 * np.pi) * np.sqrt(a2 / np.pi)
    g = np.linspace(50, 5000, 200001); k = 2 * np.pi * g / ac.C
    y = np.cos(k * l1) * np.cos(k * l2e) - (a1 / a2) * np.sin(k * l1) * np.sin(k * l2e)
    roots = g[:-1][np.sign(y[:-1]) != np.sign(y[1:])]
    got = np.array([p[0] for p in ac.peaks(F, h, n=4)])
    assert np.allclose(got, roots[:4], rtol=0.03)


def test_closed_side_branch_makes_a_zero_at_its_quarter_wave():
    n = 40
    b = ac.Branch(at=5, area=[1.0], length=[2.0])
    h0 = ac.tract_response(np.full(n, 4.0), np.full(n, 0.4375), F)
    h1 = ac.tract_response(np.full(n, 4.0), np.full(n, 0.4375), F, [b])
    dip = F[np.argmin(np.abs(h1) / np.abs(h0))]
    assert abs(dip - ac.C / (4 * 2.0)) < 60


def test_closed_velum_removes_the_nose_and_open_velum_changes_the_sound():
    n = 40
    nose = lambda p: ac.Branch(20, np.full(10, 2.0), np.full(10, 1.1), True, p)
    base = ac.tract_response(np.full(n, 4.0), np.full(n, 0.4375), F)
    shut = ac.tract_response(np.full(n, 4.0), np.full(n, 0.4375), F, [nose(0.0)])
    opened = ac.tract_response(np.full(n, 4.0), np.full(n, 0.4375), F, [nose(1.0)])
    assert np.allclose(base, shut, rtol=1e-3)
    assert np.max(np.abs(20 * np.log10(np.abs(opened / base)))) > 6


def test_batch_and_single_agree_and_field_matches_lip_pressure():
    rng = np.random.default_rng(0)
    a = rng.uniform(0.3, 8, (3, 30)); l = np.full(30, 0.58)
    hb = ac.tract_response(a, l, F)
    h, p = ac.tract_response(a[1], l, F, field=True)
    assert np.allclose(hb[1], h)
    assert np.allclose(p[-1], ac.radiation(np.array([[a[1, -1]]]), 2 * np.pi * F[None])[0] * h)


def test_losses_give_speechlike_bandwidths():
    h = ac.tract_response(np.full(40, 4.0), np.full(40, 0.4375), F)
    bw = [p[2] for p in ac.peaks(F, h, n=3)]
    assert all(20 < b < 200 for b in bw), bw
