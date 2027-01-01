"""Toroidal domains. Parameters are (u, t, v): t goes round the torus, on the
exact NURBS circle, and (u, v) covers the cross-section in the (R, Z) plane."""
import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from derham import DeRham, Splines


def nurbs_circle(t):
    """Unit circle as four rational quadratic arcs, with its derivative.
    The parametrisation is exact in shape but only C^1 where arcs meet."""
    q = np.minimum(np.floor(4 * t), 3).astype(int)
    s, w = 4 * t - q, np.sqrt(0.5)
    b = np.stack([(1 - s)**2, 2 * w * s * (1 - s), s**2])
    db = 4 * np.stack([-2 * (1 - s), 2 * w * (1 - 2 * s), 2 * s])
    P = np.array([[1, 0], [1, 1], [0, 1]], float)
    W, dW = b.sum(0), db.sum(0)
    c = P.T @ b / W
    dc = (P.T @ db - c * dW) / W
    a = q * np.pi / 2
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.einsum("ijn,jn->in", rot, c), np.einsum("ijn,jn->in", rot, dc)


def revolve(section):
    """section(u, v) -> R, Z and their derivatives Ru, Rv, Zu, Zv on the grid."""
    def F(u, t, v):
        R, Z, Ru, Rv, Zu, Zv = [a[:, None, :] for a in section(u, v)]
        (c, s), (dc, ds) = [a[:, None, :, None] for a in nurbs_circle(t)]
        o = np.ones((1, len(t), 1))
        X = np.stack([R * c[0], R * s[0], Z * o], -1)
        DF = np.stack([np.stack([Ru * c[0], R * dc[0], Rv * c[0]], -1),
                       np.stack([Ru * s[0], R * ds[0], Rv * s[0]], -1),
                       np.stack([Zu * o, 0 * R * o, Zv * o], -1)], -2)
        return X, DF
    return F


def rectangle(R1, R2, h):
    def section(u, v):
        U, V = np.meshgrid(u, v, indexing="ij")
        o = np.ones_like(U)
        return R1 + (R2 - R1) * U, h * V, (R2 - R1) * o, 0 * o, 0 * o, h * o
    return section


# Control points (R, Z) in metres of a D-shaped chamber, a biquadratic patch.
D_NET = np.array([[[4.1, -2.8], [4.1, 0.0], [4.1, 2.8]],
                  [[5.4, -5.0], [6.2, 0.0], [5.4, 5.0]],
                  [[7.4, -3.0], [9.0, 0.0], [7.4, 3.0]]])


def d_chamber(net=D_NET):
    def b(x):
        return np.stack([(1 - x)**2, 2 * x * (1 - x), x**2]), np.stack([2 * x - 2, 2 - 4 * x, 2 * x])

    def section(u, v):
        (bu, du), (bv, dv) = b(u), b(v)
        ev = lambda a, c: np.einsum("iu,jv,ijk->kuv", a, c, net)
        (R, Z), (Ru, Zu), (Rv, Zv) = ev(bu, bv), ev(du, bv), ev(bu, dv)
        return R, Z, Ru, Rv, Zu, Zv
    return section


def d_curve(R0, a, kappa, delta, n=16):
    """Periodic cubic spline through n points of the usual D-shaped curve."""
    x = np.linspace(0, 1, n + 1)
    th = 2 * np.pi * x
    P = np.c_[R0 + a * np.cos(th + np.arcsin(delta) * np.sin(th)), kappa * a * np.sin(th)]
    P[-1] = P[0]
    return make_interp_spline(x, P, k=3, bc_type="periodic")


def shell(inner, outer):
    """Ruled surface between two closed curves: the gap between plasma and wall."""
    di, do = inner.derivative(), outer.derivative()

    def section(u, v):
        a, b, da, db = [f(v).T[:, None, :] for f in (inner, outer, di, do)]
        u = u[:, None]
        P, Pu, Pv = (1 - u) * a + u * b, (b - a) * np.ones_like(u), (1 - u) * da + u * db
        return P[0], P[1], Pu[0], Pv[0], Pu[1], Pv[1]
    return section


def torus(section, p, nu, nt, nv, hollow=False, nq=None):
    """Complex on a torus. nt must be a multiple of 4, so that the arcs of the
    circle meet at knots; there the splines are C^1, like the circle."""
    if nt % 4:
        raise ValueError("nt must be a multiple of 4")
    arcs = {k / 4: max(1, p - 1) for k in range(4)}
    return DeRham([Splines(p, np.linspace(0, 1, nu + 1)),
                   Splines(p, np.linspace(0, 1, nt + 1), True, arcs),
                   Splines(p, np.linspace(0, 1, nv + 1), hollow)], revolve(section), nq)
