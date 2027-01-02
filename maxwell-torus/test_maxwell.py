"""Fast checks; run with pytest."""
import numpy as np
import scipy.linalg as la

from derham import betti, cavity_matrices, harmonic
from exact import coaxial_spectrum
from geometry import d_chamber, torus
from tokamak import GAP, dual_energy, vacuum_field
from validate import SQUARE, harmonic_error, mode_error


def test_complex_is_exact_in_integers():
    c = torus(SQUARE, 3, 2, 4, 2)
    assert abs(c.curl @ c.grad).max() == 0 and abs(c.div @ c.curl).max() == 0
    assert set(np.unique(c.curl.data)) <= {-1.0, 0.0, 1.0}


def test_betti_numbers():
    solid, gap = torus(d_chamber(), 2, 2, 4, 2), torus(GAP, 2, 1, 4, 16, True)
    assert betti(solid) == (1, 1, 0, 0) and betti(solid, True) == (0, 0, 1, 1)
    assert betti(gap) == (1, 2, 1, 0) and betti(gap, True) == (0, 1, 2, 1)


def test_harmonic_field_is_closed_and_orthogonal_to_gradients():
    c = torus(GAP, 2, 1, 4, 16, True)
    M1 = c.mass(1)
    for i in (1, 2):
        h = harmonic(c, i, M1)
        assert abs(c.curl @ h).max() < 1e-12
        assert abs(c.grad.T @ (M1 @ h)).max() < 1e-9 * abs(M1 @ h).max()


def test_toroidal_field_converges_to_one_over_R():
    for p in (1, 2, 3):
        assert np.log2(harmonic_error(p, 16) / harmonic_error(p, 32)) > p - 0.2


def test_cavity_eigenvalues_converge_at_twice_the_degree():
    assert np.log2(mode_error(2, 3) / mode_error(2, 6)) > 3.7


def test_no_spurious_modes():
    c = torus(SQUARE, 2, 3, 16, 3)
    K, M, _ = cavity_matrices(c)
    e = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    exact = np.array([k for k, _ in coaxial_spectrum(1, 2, 1, 16)])
    zero = np.sum(e < 1e-6)
    assert zero == len(c.interior(0))          # the gradients, and nothing else
    assert np.sum(e < 16) - zero == len(exact)
    assert np.allclose(e[zero:zero + len(exact)], exact, rtol=4e-3)


def test_poloidal_energy_is_bracketed():
    _, _, upper, _ = vacuum_field(3, 2, 4, 16)
    lower = dual_energy(3, 2, 16)
    assert lower < upper and (upper - lower) / upper < 1e-4


def test_equilibrium_matches_the_exact_solution():
    from derham import Splines
    from equilibrium import LAMBDA, PSI_AXIS, Annulus, psi_hat, solve_psi
    sec, err, x, v = Annulus(), [], np.linspace(0, 1, 41), np.linspace(0, 1, 201)
    for n in (64, 128):
        su, sv = Splines(3, np.linspace(0, 1, 9)), Splines(3, np.linspace(0, 1, n + 1), True)
        R, Z = sec(x, v)[:2]
        err.append(abs(su.B(x) @ solve_psi(sec, su, sv) @ sv.B(v).T + LAMBDA * psi_hat(R, Z)).max() / (-LAMBDA * PSI_AXIS))
    assert err[1] < 1e-3 and err[0] / err[1] > 8


def test_coil_field_matches_biot_savart_and_has_no_divergence():
    from elm_coils import ROWS, Model, biot_savart, segments
    m = Model(8, 48, 64)
    parts = m.coil_potentials()
    b = m.curl(parts[1][0])
    div = np.diff(b[0], axis=0) + b[1] - np.roll(b[1], 1, 1) + b[2] - np.roll(b[2], 1, 2)
    assert abs(div).max() < 1e-12 * abs(b[1]).max()
    rng = np.random.default_rng(0)
    u, t, v = rng.uniform(0, 0.6, 300), rng.uniform(0, 1, 300), rng.uniform(0, 1, 300)
    X, B = m.evaluate(b, u, t, v)
    exact = biot_savart(X, *segments("middle", True), True)
    assert np.linalg.norm(B - exact) < 0.02 * np.linalg.norm(exact)
