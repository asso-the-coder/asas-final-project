import numpy as np
import pytest

from asas.simulator.anatomy import HI, IX, LO, NAMES, Speaker


@pytest.fixture(scope="module", params=["male", "t2"])
def sp(request):
    return Speaker.load(request.param)


def test_neutral_tube_is_human_sized(sp):
    area, length, branches, _ = sp.tube(sp.mean)
    assert 14 < np.sum(length) < 22
    assert (area > 0).all() and area.max() < 20


def test_every_allowed_setting_gives_a_finite_tube_and_response(sp):
    p = np.random.default_rng(0).uniform(LO, HI, (200, len(NAMES)))
    area, length, _, _ = sp.tube(p)
    assert np.isfinite(area).all() and (area > 0).all() and np.isfinite(length).all()
    assert np.isfinite(sp.response(p, np.arange(80.0, 5000, 90.0))).all()


def test_scale_changes_length_but_not_shape():
    a, b = Speaker.load("male"), Speaker.load("male", 0.8)
    la, lb = a.tube(a.mean)[1].sum(), b.tube(b.mean)[1].sum()
    assert lb / la == pytest.approx(0.8, abs=0.03)


def test_settings_move_the_tongue_in_the_named_direction():
    sp = Speaker.load("male")
    mean = sp.mean.copy()
    base = sp.gaps(mean)[0][0]

    def moved(name, by):
        p = mean.copy(); p[IX[name]] += by
        return sp.gaps(p)[0][0] - base

    n = len(base)
    assert moved("body_y", 0.4)[n // 2: int(0.8 * n)].mean() < -0.05       # higher body: narrower at the palate
    assert moved("root", 0.5)[2: n // 3].mean() < -0.05                    # root back: narrower throat
    assert moved("jaw", 0.5)[-8:].mean() > 0.05                            # jaw down: wider front


def test_velum_opens_the_nose():
    sp = Speaker.load("male")
    p = sp.mean.copy(); f = np.arange(100.0, 3000, 20)
    p[IX["velum"]] = 0; closed = np.abs(sp.response(p, f)[0])
    p[IX["velum"]] = 1.0; opened = np.abs(sp.response(p, f)[0])
    assert np.max(np.abs(20 * np.log10(opened / closed))) > 3


def test_larynx_down_lowers_the_resonances():
    from asas.simulator.acoustics import peaks
    sp = Speaker.load("male"); f = np.arange(100.0, 4500, 5)
    p = sp.mean.copy(); q = p.copy()
    p[IX["larynx"]], q[IX["larynx"]] = -1.0, 1.0
    lp, lq = sp.tube(p)[1].sum(), sp.tube(q)[1].sum()
    assert abs(lp - lq) > 0.8
    long, short = (p, q) if lp > lq else (q, p)
    f1 = [np.mean([x[0] for x in peaks(f, np.abs(sp.response(z, f)[0]), hi=4400, n=4)]) for z in (long, short)]
    assert f1[0] < f1[1]
