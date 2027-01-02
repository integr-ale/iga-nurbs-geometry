"""Animates the computed fields. Writes tokamak.gif.

The vacuum field is static: there the motion only follows a field line. The
chamber modes do oscillate: with E(t) = E0 cos(wt), Faraday's law gives
c B(t) = -(curl E0 / k) sin(wt).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from tokamak import A, DELTA, KAPPA, LIGHT, R0, chamber_modes, d_curve, safety_factor, vacuum_field, winding

FRAMES, PERIODS = 72, 2


def two_form(c, b, pts):
    """Cartesian vectors of a 2-form on a tensor grid (Piola map)."""
    X, DF = c.geometry(*pts)
    bs = c.basis(2, pts)
    parts = np.split(b, np.cumsum([m.shape[1] for m in bs])[:-1])
    v = np.stack([m @ q for m, q in zip(bs, parts)], -1).reshape(X.shape)
    return np.einsum("...ij,...j->...i", DF, v) / np.linalg.det(DF)[..., None]


def wall_field(c, vecs, t, n=14):
    """Closed outline of the section swept round the torus, and E.n on it."""
    s, o = np.linspace(0, 1, n), np.array
    X, En = [], []
    for u, v, axis, sign in ((s, o([0.]), 2, -1), (o([1.]), s, 0, 1), (s[::-1], o([1.]), 2, 1), (o([0.]), s[::-1], 0, -1)):
        pts = [np.sort(u), t, np.sort(v)]
        flip = slice(None, None, -1) if (len(u) > 1 and u[0] > u[-1]) or (len(v) > 1 and v[0] > v[-1]) else slice(None)
        x, DF = c.geometry(*pts)
        nrm = sign * np.linalg.inv(DF)[..., axis, :]
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        e = [(c.field(w, pts)[1] * nrm).sum(-1) for w in vecs]
        shape = lambda a: np.moveaxis(a.reshape((a.shape[0], len(t), a.shape[2]) + a.shape[3:]), 1, 0).reshape((len(t), -1) + a.shape[3:])[:, flip]
        X.append(shape(x))
        En.append(np.stack([shape(a) for a in e], -1))
    return np.concatenate(X, 1), np.concatenate(En, 1)


def main():
    c, h, _, _ = vacuum_field(3, 3, 8, 32)
    m, f, vec = chamber_modes(3, 4, 7)
    k = 2 * np.pi * f * 1e6 / LIGHT
    print("modes used (MHz):", f[:3])

    # field line on the plasma surface
    turns, g = 4, np.linspace(0, 1, 401)
    slope = winding(c, h, 0.1, g)[0][0]
    turn = np.r_[0, np.cumsum((slope[1:] + slope[:-1]) / 2) * g[1]]
    vv = np.tile(g[:-1], turns)
    phi = 2 * np.pi * (turn[:-1] + np.arange(turns)[:, None] * turn[-1]).ravel()
    curve = d_curve(R0, A, KAPPA, DELTA)
    P, T = curve(vv), curve.derivative()(vv)
    line = np.stack([P[:, 0] * np.cos(phi), P[:, 0] * np.sin(phi), P[:, 1]])
    normal = np.stack([T[:, 1] * np.cos(phi), T[:, 1] * np.sin(phi), -T[:, 0]])
    elev, azim = 38, -60
    el, az = np.radians([elev, azim])
    front = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]) @ normal > 0
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line), axis=0))]
    surf, _ = c.geometry(np.array([0.0]), np.linspace(0, 1, 73), np.linspace(0, 1, 49))

    # rotating wave, E.n on the wall (colour goes as its square root): the two degenerate modes a quarter period apart
    Xw, En = wall_field(m, [vec[:, 1], vec[:, 2]], np.linspace(0, 1, 97))
    top = np.hypot(En[..., 0], En[..., 1]).max()

    # lowest mode on the section phi = 0
    x, zero = np.linspace(0, 1, 61), np.array([0.0])
    S, E = m.field(vec[:, 0], [x, zero, x])
    S, E = S[:, 0][..., [0, 2]], E[:, 0][..., [0, 2]]
    cB = -two_form(m, m.curl @ vec[:, 0], [x, zero, x])[:, 0, :, 1] / k[0]
    M1, M2, K1 = m.mass(1), m.mass(2), m.curl @ vec[:, 0]
    print("energy ratio B/E:", (K1 @ M2 @ K1) / k[0]**2 / (vec[:, 0] @ M1 @ vec[:, 0]))
    emax, bmax = np.linalg.norm(E, axis=-1).max(), abs(cB).max()

    plt.rcParams.update({"font.size": 11})
    fig = plt.figure(figsize=(6, 10.4), dpi=100)
    lim = R0 + A

    def stage(rect, text):
        x0, y0, wd, ht = rect                      # taller than it looks, so nothing is clipped
        a = fig.add_axes([x0, y0 + ht / 2 - 0.27, wd, 0.54], projection="3d", computed_zorder=False)
        a.patch.set_visible(False)
        a.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim / 2, lim / 2))
        a.set_box_aspect((2, 2, 1), zoom=0.88)
        a.view_init(elev, azim)
        a.set_axis_off()
        fig.text(0.04, rect[1] + rect[3] + 0.008, text)
        return a

    a = stage([0.05, 0.69, 0.9, 0.275], f"Static field: a line winding round the plasma, q = {safety_factor(c, h):.2f}")
    a.plot_surface(*surf[0].transpose(2, 0, 1), color="#DCE6EE", lw=0, alpha=0.5, rstride=1, cstride=1)
    back, = a.plot([], [], [], color="#D9A0A0", lw=0.9)
    fore, = a.plot([], [], [], color="#B2182B", lw=2)
    dot, = a.plot([], [], [], "o", color="#67001F", ms=6)
    w = stage([0.05, 0.365, 0.9, 0.275], f"Empty chamber, {f[1]:.1f} MHz: a wave running round, seen on the wall")
    cmap, state = plt.get_cmap("RdBu_r"), {}
    b1, b2 = fig.add_axes([0.10, 0.05, 0.36, 0.25]), fig.add_axes([0.58, 0.05, 0.36, 0.25])
    im1 = b1.pcolormesh(S[..., 0], S[..., 1], np.zeros(S.shape[:2]), cmap="viridis", vmin=0, vmax=emax, shading="gouraud")
    im2 = b2.pcolormesh(S[..., 0], S[..., 1], np.zeros(S.shape[:2]), cmap="RdBu_r", vmin=-bmax, vmax=bmax, shading="gouraud")
    i = np.ix_(range(5, 60, 10), range(5, 60, 7))
    quiv = b1.quiver(S[..., 0][i], S[..., 1][i], E[..., 0][i], E[..., 1][i], color="white", scale=emax * 7, width=0.009)
    for b, s in ((b1, "|E| and direction"), (b2, "Toroidal magnetic field")):
        b.set_aspect("equal")
        b.set(xlim=(3.6, 8.7), ylim=(-4.4, 4.4), xticks=[4, 6, 8], yticks=[-4, 0, 4], xlabel="R (m)")
        b.set_title(s, loc="left", fontsize=11)
        b.spines[["top", "right"]].set_visible(False)
    b1.set_ylabel("Z (m)")
    fig.text(0.04, 0.338, f"Empty chamber, {f[0]:.1f} MHz: cross-section of the lowest mode")
    clock = fig.text(0.96, 0.338, "", ha="right", color="#555555")

    def draw(j):
        n = max(2, np.searchsorted(arc, arc[-1] * (j + 1) / FRAMES))
        L, vis = line[:, :n], front[:n]
        fore.set_data_3d(*np.where(vis, L, np.nan))
        back.set_data_3d(*np.where(vis, np.nan, L))
        dot.set_data_3d(*L[:, -1:])
        wt = 2 * np.pi * PERIODS * j / FRAMES
        if "s" in state:
            state["s"].remove()
        e = En[..., 0] * np.cos(wt) + En[..., 1] * np.sin(wt)
        e = (e[1:, 1:] + e[1:, :-1] + e[:-1, 1:] + e[:-1, :-1]) / 4
        state["s"] = w.plot_surface(*Xw.transpose(2, 0, 1), facecolors=cmap(0.5 + np.sign(e) * np.sqrt(abs(e) / top) / 2), rstride=1, cstride=1,
                                    lw=0, antialiased=False, shade=False)
        im1.set_array(np.linalg.norm(E, axis=-1) * abs(np.cos(wt)))
        quiv.set_UVC(E[..., 0][i] * np.cos(wt), E[..., 1][i] * np.cos(wt))
        im2.set_array(cB * np.sin(wt))
        clock.set_text(f"{wt / (2 * np.pi * f[0]) * 1e3:.0f} ns")

    if len(sys.argv) > 1:                          # still frames, for checking
        for j in map(int, sys.argv[1:]):
            draw(j)
            fig.savefig(f"frame{j}.png")
        return
    FuncAnimation(fig, draw, frames=FRAMES).save("tokamak.gif", PillowWriter(fps=15))


if __name__ == "__main__":
    main()
