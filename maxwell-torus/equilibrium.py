"""Plasma equilibrium with an X-point, in ITER-like dimensions.

Solov'ev profiles make the Grad-Shafranov equation linear. The exact solution of
Cerfon and Freidberg (Phys. Plasmas 17, 032502, 2010) gives the boundary data and
a check; the field itself uses psi as solved here with splines.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq, minimize

from derham import Splines

MU0 = 4e-7 * np.pi
R0, EPS, KAPPA, DELTA, A = 6.2, 0.32, 1.7, 0.33, -0.155
B0, IP = 5.3, 15e6


def _terms(x, y):
    """Particular part and the twelve homogeneous solutions, in units of R0."""
    L = np.log(x)
    return [x**4 / 8 + A * (x**2 * L / 2 - x**4 / 8),
            1 + 0 * x, x**2, y**2 - x**2 * L, x**4 - 4 * x**2 * y**2,
            2 * y**4 - 9 * y**2 * x**2 + 3 * x**4 * L - 12 * x**2 * y**2 * L,
            x**6 - 12 * x**4 * y**2 + 8 * x**2 * y**4,
            8 * y**6 - 140 * y**4 * x**2 + 75 * y**2 * x**4 - 15 * x**6 * L + 180 * x**4 * y**2 * L - 120 * x**2 * y**4 * L,
            y, y * x**2, y**3 - 3 * y * x**2 * L, 3 * y * x**4 - 4 * y**3 * x**2,
            8 * y**5 - 45 * y * x**4 - 80 * y**3 * x**2 * L + 60 * y * x**4 * L]


def _jet(x, y, h=2e-4):
    """Value, first and second derivatives of every term (fourth order)."""
    f = lambda a, b: np.array(_terms(np.float64(x + a), np.float64(y + b)))
    d1 = lambda g: (g(-2 * h) - 8 * g(-h) + 8 * g(h) - g(2 * h)) / (12 * h)
    d2 = lambda g: (-g(-2 * h) + 16 * g(-h) - 30 * g(0) + 16 * g(h) - g(2 * h)) / (12 * h * h)
    gx, gy = lambda a: f(a, 0), lambda b: f(0, b)
    return f(0, 0), d1(gx), d1(gy), d2(gx), d2(gy)


def _coefficients():
    e, k, d = EPS, KAPPA, DELTA
    al = np.arcsin(d)
    out, inn, top = _jet(1 + e, 0), _jet(1 - e, 0), _jet(1 - d * e, k * e)
    sep = _jet(1 - 1.1 * d * e, -1.1 * k * e)
    rows = [out[0], inn[0], top[0], sep[0], out[2], inn[2], top[1], sep[1], sep[2],
            out[4] - (1 + al)**2 / (e * k**2) * out[1],
            inn[4] + (1 - al)**2 / (e * k**2) * inn[1],
            top[3] - k / (e * np.cos(al)**2) * top[2]]
    M = np.array(rows)
    return np.linalg.solve(M[:, 1:], -M[:, 0])


COEF = _coefficients()
XPOINT = np.array([1 - 1.1 * DELTA * EPS, -1.1 * KAPPA * EPS]) * R0


def psi_hat(R, Z):
    """Dimensionless exact flux: 0 on the separatrix, negative inside."""
    t = _terms(R / R0, Z / R0)
    return t[0] + sum(c * f for c, f in zip(COEF, t[1:]))


AXIS = minimize(lambda p: psi_hat(*p), [6.4, 0.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15}).x
PSI_AXIS = psi_hat(*AXIS)


def psi_norm(R, Z):
    """0 on the magnetic axis, 1 on the separatrix."""
    return 1 - psi_hat(R, Z) / PSI_AXIS


def radius(level, theta):
    """Distance from the axis to a flux surface along each ray."""
    f = lambda r, t: psi_norm(AXIS[0] + r * np.cos(t), AXIS[1] + r * np.sin(t)) - level
    r = []
    for t in np.atleast_1d(theta):
        s = np.linspace(0.01, 6, 1200)
        s = s[AXIS[0] + s * np.cos(t) > 1.0]
        i = np.flatnonzero(f(s, t) > 0)[0]
        r.append(brentq(f, s[i - 1], s[i], args=(t,)))
    return np.array(r)


def plasma_scale():
    """Factor from psi_hat to webers per radian, from the plasma current."""
    th, w = (np.arange(720) + 0.5) * np.pi / 360, np.pi / 360
    x, g = np.polynomial.legendre.leggauss(40)
    r = radius(1 - 1e-9, th)[:, None] * (x + 1) / 2
    R = AXIS[0] + r * np.cos(th)[:, None]
    f = ((1 - A) * (R / R0)**2 + A) / R0**2 / R
    return MU0 * IP / np.sum(f * r * w * g * radius(1 - 1e-9, th)[:, None] / 2)


LAMBDA = plasma_scale()
F0 = R0 * B0


def toroidal_F(psi):
    """R times the toroidal field; psi in Wb/rad, 0 on the separatrix."""
    return np.sqrt(F0**2 + 2 * LAMBDA * A / R0**2 * psi)


class Annulus:
    """(u, v) -> (R, Z): between a flux surface and a smooth first wall, which
    encloses the X-point. Both curves are cubic splines in the polar angle."""

    def __init__(self, level=0.35, knots=32, gap=0.17):
        v = np.linspace(0, 1, knots + 1)
        th = 2 * np.pi * v
        rin = radius(level, th)
        fine = np.linspace(0, 2 * np.pi, 361)
        rs = radius(0.9999, fine)
        below = np.exp(-((fine - np.arctan2(*(XPOINT - AXIS)[::-1]) % (2 * np.pi)) / 0.45)**2)
        rw = np.interp(th, fine, rs + gap + 0.38 * below)
        close = lambda r: make_interp_spline(v, np.r_[r[:-1], r[0]], k=3, bc_type="periodic")
        self.a, self.b = close(rin), close(rw)

    def __call__(self, u, v):
        """Tensor grid: R, Z, Ru, Rv, Zu, Zv."""
        return self.at(u[:, None], v[None, :])

    def at(self, u, v):
        v = v % 1
        a, b, da, db = self.a(v), self.b(v), self.a.derivative()(v), self.b.derivative()(v)
        r, ru, rv = a + u * (b - a), b - a, da + u * (db - da)
        c, s, w = np.cos(2 * np.pi * v), np.sin(2 * np.pi * v), 2 * np.pi
        o = np.ones(np.broadcast(u, v).shape)
        return ((AXIS[0] + r * c) * o, (AXIS[1] + r * s) * o, ru * c * o, (rv * c - w * r * s) * o,
                ru * s * o, (rv * s + w * r * c) * o)


def solve_psi(section, su, sv):
    """Grad-Shafranov on the annulus: spline coefficients of psi in Wb/rad."""
    (u, wu), (v, wv) = su.quadrature(su.p + 2), sv.quadrature(sv.p + 2)
    R, Z, Ru, Rv, Zu, Zv = section(u, v)
    J, w = Ru * Zv - Rv * Zu, np.outer(wu, wv)
    assert J.min() > 0
    Bu, Bv, Gu, Gv = su.B(u), sv.B(v), su.D(u) @ su.d, sv.D(v) @ sv.d
    G = [sp.kron(Gu, Bv).tocsr(), sp.kron(Bu, Gv).tocsr()]
    W = [[Rv**2 + Zv**2, -(Ru * Rv + Zu * Zv)], [None, Ru**2 + Zu**2]]
    W[1][0] = W[0][1]
    K = sum(G[i].T @ G[j].multiply((w / (R * J) * W[i][j]).reshape(-1, 1)).tocsr() for i in range(2) for j in range(2)).tocsc()
    source = LAMBDA * ((1 - A) * (R / R0)**2 + A) / R0**2
    rhs = sp.kron(Bu, Bv).T @ (w * J * source / R).ravel()
    x = np.zeros((su.n, sv.n))
    g = greville(sv)
    for i, uu in ((0, 0.0), (-1, 1.0)):
        r = section(np.array([uu]), g)
        x[i] = np.linalg.solve(sv.B(g).toarray(), -LAMBDA * psi_hat(r[0][0], r[1][0]))
    x = x.ravel()
    f = np.arange(sv.n, x.size - sv.n)
    x[f] = spla.spsolve(K[f][:, f], (rhs - K @ x)[f])
    return x.reshape(su.n, sv.n)


def greville(s):
    """Interpolation points of a uniform periodic spline (odd degree) or clamped."""
    if s.periodic:
        return s.breaks[:-1]
    return np.array([s.T[i + 1:i + s.p + 1].mean() for i in range(s.n)])
