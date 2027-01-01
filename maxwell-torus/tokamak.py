"""Vacuum field and cavity modes of a tokamak-sized torus. Writes tokamak.png.

Between the plasma and a conducting wall there is no current, so B is harmonic
and tangent to both surfaces. That gap is T^2 x I, whose first Betti number is 2:
B is fixed by two numbers, its circulations, which by Ampere's law are the
current in the coils and the current in the plasma.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derham import Splines, cavity_modes, harmonic
from geometry import d_chamber, d_curve, shell, torus

MU0, LIGHT = 4e-7 * np.pi, 299792458.0
R0, A, KAPPA, DELTA = 6.2, 2.0, 1.7, 0.33      # metres; close to ITER
B0, IP = 5.3, 15e6                             # tesla on the axis, ampere
WALL = 1.25                                    # wall / plasma minor radius
GAP = shell(d_curve(R0, A, KAPPA, DELTA), d_curve(R0, WALL * A, KAPPA, DELTA))


def section_problem(section, p, nu, nv, closed):
    """int |grad f|^2 / R and int f^2 / R over the cross-section, in splines:
    the 2D form that axisymmetric fields satisfy. Used only as a cross-check."""
    s = [Splines(p, np.linspace(0, 1, nu + 1)), Splines(p, np.linspace(0, 1, nv + 1), closed)]
    (u, wu), (v, wv) = [a.quadrature(p + 2) for a in s]
    R, Z, Ru, Rv, Zu, Zv = section(u, v)
    J, w = Ru * Zv - Rv * Zu, np.outer(wu, wv) / R
    N = sp.kron(s[0].B(u), s[1].B(v)).tocsr()
    G = [sp.kron(s[0].D(u) @ s[0].d, s[1].B(v)).tocsr(), sp.kron(s[0].B(u), s[1].D(v) @ s[1].d).tocsr()]
    off = -(Ru * Rv + Zu * Zv)
    W = np.stack([Rv**2 + Zv**2, off, off, Ru**2 + Zu**2], -1).reshape(-1, 2, 2) * (w / J).reshape(-1, 1, 1)
    K = sum(G[i].T @ G[j].multiply(W[:, i, j][:, None]).tocsr() for i in range(2) for j in range(2))
    return K.tocsc(), (N.T @ N.multiply((w * J).reshape(-1, 1)).tocsr()).tocsc(), s


def dual_energy(p, nu, nv):
    """Energy of the unit poloidal harmonic field from the flux function psi,
    B = grad psi x grad phi. Minimising over psi bounds the energy from below,
    the 3D solution bounds it from above."""
    K, _, s = section_problem(GAP, p, nu, nv, True)
    m = s[1].n
    psi = np.zeros(K.shape[0])
    psi[-m:] = 1                               # 0 on the plasma, 1 on the wall
    f = np.arange(m, K.shape[0] - m)
    psi[f] = spla.spsolve(K[f][:, f], -(K @ psi)[f])
    return 2 * np.pi / (psi @ K @ psi)


def axisymmetric_frequency(n=48):
    """Lowest mode (MHz) from the 2D problem for R H_phi, on a fine mesh."""
    K, M, _ = section_problem(d_chamber(), 3, n, n, False)
    val = spla.eigsh(K, k=2, M=M, sigma=0.15, return_eigenvectors=False)
    return LIGHT * np.sqrt(val.max()) / (2 * np.pi) / 1e6


def vacuum_field(p=3, nu=3, nt=8, nv=32):
    """B as a 1-form in tesla metre, from the two currents."""
    c = torus(GAP, p, nu, nt, nv, hollow=True)
    M1 = c.mass(1)
    tor, pol = harmonic(c, 1, M1), harmonic(c, 2, M1)
    I_coils = 2 * np.pi * R0 * B0 / MU0
    return c, MU0 * I_coils * tor + MU0 * IP * pol, pol @ M1 @ pol, I_coils


def winding(c, h, t, v):
    """Slope d phi / d theta of the field lines on the plasma surface, and
    d phi / dt; theta = 2 pi v only labels the points, q does not depend on it."""
    pts = [np.array([0.0]), np.atleast_1d(t), np.atleast_1d(v)]
    X, B = c.field(h, pts)
    _, DF = c.geometry(*pts)
    up = np.einsum("...ij,...j->...i", np.linalg.inv(DF), B)[0]    # contravariant
    x, y, dx, dy = X[0, ..., 0], X[0, ..., 1], DF[0, ..., 0, 1], DF[0, ..., 1, 1]
    dphi = (x * dy - y * dx) / (x**2 + y**2)
    return up[..., 1] * dphi / up[..., 2] / (2 * np.pi), dphi


def safety_factor(c, h):
    """Toroidal turns per poloidal turn on the plasma surface."""
    v, w = c.s[2].quadrature(8)
    return (winding(c, h, (np.arange(64) + 0.5) / 64, v)[0] @ w).mean()


def chamber_modes(p, n, k=7):
    """Lowest frequencies in MHz of the empty D-shaped chamber."""
    c = torus(d_chamber(), p, n, 4 * n, n)
    val, vec = cavity_modes(c, 0.28, k)
    return c, LIGHT * np.sqrt(val) / (2 * np.pi) / 1e6, vec


def main():
    print("Energy integral of the unit poloidal field (metres)")
    for nu, nt, nv in ((2, 4, 16), (3, 8, 32), (4, 8, 48)):
        c, h, upper, I = vacuum_field(3, nu, nt, nv)
        print(f"  {nu}x{nt}x{nv}: {dual_energy(3, nu, nv):.8f} < exact < {upper:.8f}   q = {safety_factor(c, h):.4f}")
    print(f"  coil current {I / 1e6:.1f} MA, plasma current {IP / 1e6:.0f} MA")
    print("Lowest frequencies of the D-shaped chamber (MHz)")
    for n in (3, 4, 5):
        m, f, vec = chamber_modes(3, n)
        print(f"  {n}x{4 * n}x{n}:", np.round(f, 4))
    print(f"  lowest one from the 2D problem: {axisymmetric_frequency():.4f}")
    plot(c, h, m, vec[:, 0], f[0])


def plot(c, h, m, e, f):
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left"})
    fig = plt.figure(figsize=(13, 4.6))
    ax = fig.add_axes([0.0, 0.02, 0.40, 0.88], projection="3d", computed_zorder=False)
    elev, azim, turns = 38, -60, 4
    t, v = np.linspace(0, 1, 97), np.linspace(0, 1, 65)
    X, _ = c.geometry(np.array([0.0]), t, v)
    ax.plot_surface(*X[0].transpose(2, 0, 1), color="#DCE6EE", lw=0, alpha=0.5, rstride=1, cstride=1)
    # one field line on the plasma surface; the field does not depend on phi
    g = np.linspace(0, 1, 401)
    slope = winding(c, h, 0.1, g)[0][0]
    turn = np.r_[0, np.cumsum((slope[1:] + slope[:-1]) / 2) * g[1]]
    vv = np.tile(g[:-1], turns)
    phi = 2 * np.pi * (turn[:-1] + np.arange(turns)[:, None] * turn[-1]).ravel()
    curve = d_curve(R0, A, KAPPA, DELTA)
    P, T = curve(vv), curve.derivative()(vv)
    line = np.c_[P[:, 0] * np.cos(phi), P[:, 0] * np.sin(phi), P[:, 1]]
    normal = np.c_[T[:, 1] * np.cos(phi), T[:, 1] * np.sin(phi), -T[:, 0]]
    el, az = np.radians([elev, azim])
    front = normal @ [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)] > 0
    ax.plot(*np.where(front, np.nan, line.T), color="#D9A0A0", lw=0.8)
    ax.plot(*np.where(front, line.T, np.nan), color="#B2182B", lw=1.8)
    lim = R0 + A
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim / 2, lim / 2))
    ax.set_box_aspect((2, 2, 1), zoom=1.3)
    ax.view_init(elev, azim)
    ax.set_axis_off()
    fig.text(0.02, 0.925, f"Field line on the plasma surface, q = {turn[-1]:.2f}")

    u, v = np.linspace(0, 1, 25), np.linspace(0, 1, 241)
    X, B = c.field(h, [u, np.array([0.0]), v])      # at phi = 0, x = R and y = phi
    X, B = X[:, 0], B[:, 0]
    a = fig.add_axes([0.44, 0.13, 0.20, 0.74])
    im = a.pcolormesh(X[..., 0], X[..., 2], np.hypot(B[..., 0], B[..., 2]), cmap="viridis", shading="gouraud", rasterized=True)
    for i, lab in ((0, "plasma"), (-1, "wall")):
        a.plot(X[i, :, 0], X[i, :, 2], color="#333333", lw=1.2)
    a.text(R0, 0, "plasma\n(not modelled)", ha="center", va="center")
    fig.colorbar(im, cax=fig.add_axes([0.645, 0.20, 0.010, 0.60]), label="Poloidal field (T)")
    a.set_title("Field between plasma and wall")

    b = fig.add_axes([0.74, 0.13, 0.20, 0.74])
    x = np.linspace(0, 1, 81)
    X, E = m.field(e, [x, np.array([0.0]), x])
    E = np.linalg.norm(E[:, 0], axis=-1)
    im = b.pcolormesh(X[:, 0, :, 0], X[:, 0, :, 2], E / E.max(), cmap="viridis", vmin=0, shading="gouraud", rasterized=True)
    fig.colorbar(im, cax=fig.add_axes([0.945, 0.20, 0.010, 0.60]), label="|E| / maximum")
    b.set_title(f"Empty chamber, {f:.1f} MHz mode")
    for z in (a, b):
        z.set_aspect("equal")
        z.set(xlim=(3.3, 9.1), ylim=(-4.6, 4.6), xticks=[4, 6, 8], yticks=[-4, -2, 0, 2, 4])
        z.set(xlabel="R (m)", ylabel="Z (m)")
        z.spines[["top", "right"]].set_visible(False)
    fig.savefig("tokamak.png", dpi=150)


if __name__ == "__main__":
    main()
