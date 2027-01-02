"""Checks of the plasma model; run with pytest."""
import numpy as np
import pytest

from elm_coils import Model
from equilibrium import PSI_AXIS, psi_hat
from plasma import Plasma


@pytest.fixture(scope="module")
def table():
    m = Model(12, 24, 128)
    return m.table(m.equilibrium_form(), 24)


def plasma(table, **k):
    return Plasma(table, **{**dict(nu=10, nv=64, planes=4, rho=0.05, sigma=20, chi=5, dt=0.02), **k})


def test_flow_conserves_energy_and_enstrophy(table):
    from plasma import brackets
    p, rng = plasma(table), np.random.default_rng(0)
    a, b = rng.normal(size=(2, 4, *p.shape))
    a[:, [0, -1]] = b[:, [0, -1]] = 0
    x = brackets(a, b, b, *p.loc, p.w)[0]
    assert abs((a * x).sum()) < 1e-13 * abs(a * x).sum()
    assert abs((b * x).sum()) < 1e-13 * abs(b * x).sum()


def test_flux_functions_do_not_vary_along_the_field(table):
    """The traced half-steps must stay on the exact flux surfaces."""
    p = plasma(table, planes=12)
    psi = lambda u, v: psi_hat(*p.section.at(u, v)[:2]) / -PSI_AXIS
    (uf, vf), (ub, vb) = p.maps(table, 0)
    inside = (np.minimum(uf, ub) > 0) & (np.maximum(uf, ub) < 1)
    assert abs(psi(uf, vf) - psi(ub, vb))[inside].max() < 2e-3
    assert np.ptp(vf - vb) > 0.01              # and they do move round the section


def test_the_quiet_plasma_decays_and_keeps_its_boundary_values(table):
    p = plasma(table, inner=0.3, drive=0.0)
    p.start(noise=0.1)
    wave = lambda: np.sqrt(((p.n - p.n.mean(0))**2).mean())
    first = wave()
    for _ in range(60):
        p.step()
    assert wave() < 0.5 * first
    assert np.allclose(p.n[:, 0], 0.3) and np.allclose(p.n[:, -1], 0)


def test_time_stepping_is_second_order(table):
    ends = []
    for k in (1, 2, 4):
        p = plasma(table, inner=2.0, dt=0.04 / k)
        x = np.linspace(0, 1, p.shape[0])[None, :, None]
        y = 2 * np.pi * np.arange(p.shape[1])[None, None] / p.shape[1]
        p.start(noise=0)
        p.n += 0.1 * np.sin(np.pi * x)**2 * np.cos(4 * y + np.arange(4)[:, None, None] * np.pi / 2)
        for _ in range(10 * k):
            p.step()
        ends.append(p.n.copy())
    ratio = np.linalg.norm(ends[0] - ends[1]) / np.linalg.norm(ends[1] - ends[2])
    assert ratio > 3.0
