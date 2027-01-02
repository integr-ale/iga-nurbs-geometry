"""Chaotic field lines: the gap between plasma and wall without axisymmetry.

The wall is displaced by a helical ripple, so the gap depends on phi. B is now a
2-form: div B = 0 exactly and B.n = 0 exactly on both walls, while curl B = 0
holds weakly. In parameters (u, t, v) the field lines are du/dt = b^u / b^t,
dv/dt = b^v / b^t, with no metric: a Hamiltonian system periodic in t.
"""
import numpy as np
import scipy.sparse.linalg as spla

from derham import DeRham, Splines, harmonic
from geometry import d_curve, nurbs_circle
from tokamak import A, B0, DELTA, IP, KAPPA, MU0, R0, WALL

INNER, OUTER = d_curve(R0, A, KAPPA, DELTA), d_curve(R0, WALL * A, KAPPA, DELTA)


def rippled_gap(eps, m, n):
    """Gap of relative width 1 + eps cos(2 pi m v - n phi)."""
    da, db = INNER.derivative(), OUTER.derivative()

    def F(u, t, v):
        (c, s), (dc, ds) = nurbs_circle(t)
        phi, dphi = np.arctan2(s, c), c * ds - s * dc
        U, V = u[:, None, None], v[None, None, :]
        a, g = INNER(v).T[:, None, None], (OUTER(v) - INNER(v)).T[:, None, None]
        av, gv = da(v).T[:, None, None], (db(v) - da(v)).T[:, None, None]
        arg = 2 * np.pi * m * V - n * phi[None, :, None]
        k, kv, kt = 1 + eps * np.cos(arg), -2 * np.pi * m * eps * np.sin(arg), n * eps * np.sin(arg) * dphi[None, :, None]
        P, Pu, Pv, Pt = a + U * k * g, k * g, av + U * (k * gv + kv * g), U * kt * g
        shape = (len(u), len(t), len(v))
        full = lambda x: np.broadcast_to(x, shape)
        (R, Z), (Ru, Zu), (Rv, Zv), (Rt, Zt) = [[full(y) for y in x] for x in (P, Pu, Pv, Pt)]
        c, s, dc, ds = [full(x[None, :, None]) for x in (c, s, dc, ds)]
        return np.stack([R * c, R * s, Z], -1), np.stack([
            np.stack([Ru * c, Rt * c + R * dc, Rv * c], -1),
            np.stack([Ru * s, Rt * s + R * ds, Rv * s], -1),
            np.stack([Zu, Zt, Zv], -1)], -2)
    return F


def solve(eps, m=3, n=1, p=3, nu=4, nt=16, nv=32):
    """Coefficients of B as a 2-form, with the coil and plasma currents given."""
    c = DeRham([Splines(p, np.linspace(0, 1, nu + 1)),
                Splines(p, np.linspace(0, 1, nt + 1), True, {k / 4: p - 1 for k in range(4)}),
                Splines(p, np.linspace(0, 1, nv + 1), True)], rippled_gap(eps, m, n))
    M1, M2, free = c.mass(1), c.mass(2), c.interior(1)
    C = c.curl[:, free]
    K = (C.T @ M2 @ C).tocsc()
    # K is singular on gradients, the data is not: a tiny shift picks a potential
    lu = spla.splu(K + 1e-9 * abs(K).max() / abs(M1).max() * M1[free][:, free].tocsc())
    one = [c.cocycle(i) for i in range(3)]
    sizes = np.cumsum([b.shape[1] for b in c.basis(1, c.x)])
    shape = [[a.nd if i == j else a.n for i, a in enumerate(c.s)] for j in range(3)]
    g = [one[j][([0, *sizes][j]):sizes[j]].reshape(shape[j]) for j in range(3)]
    gu, gt, gv = g[0][:, :1, :1], g[1][:1, :, :1], g[2][:1, :1, :]
    N = [a.n for a in c.s]
    flux = []
    for k in (1, 2):                               # unit toroidal and poloidal flux
        z = [np.zeros((N[0], c.s[1].nd, c.s[2].nd)), np.zeros((c.s[0].nd, N[1], c.s[2].nd)), np.zeros((c.s[0].nd, c.s[1].nd, N[2]))]
        z[k] = z[k] + (gu * gv if k == 1 else gu * gt)
        z = np.concatenate([a.ravel() for a in z])
        for _ in range(3):                         # refine away the shift
            z = z - C @ lu.solve(C.T @ (M2 @ z))
        flux.append(z)
    # circulations: pair with the harmonic 1-forms, int b.h dV has no metric
    h = [harmonic(c, i, M1) for i in (1, 2)]
    B1, B2 = c.basis(1, c.x), c.basis(2, c.x)
    val = lambda bs, x: np.stack([b @ y for b, y in zip(bs, np.split(x, np.cumsum([b.shape[1] for b in bs])[:-1]))])
    pair = np.array([[np.sum(c.w * (val(B2, b) * val(B1, x)).sum(0)) for x in h] for b in flux])
    gram = np.array([[x @ M1 @ y for y in h] for x in h])
    circ = pair @ np.linalg.inv(gram)              # circ[i, j]: circulation j of flux i
    w = np.linalg.solve(circ.T, [2 * np.pi * R0 * B0, MU0 * IP])
    b = w[0] * flux[0] + w[1] * flux[1]
    return c, b, {"div": abs(c.div @ b).max() / abs(b).max(), "curl": np.linalg.norm(C.T @ M2 @ b) / np.linalg.norm(M2 @ b)}


def cell_polys(s, kind):
    """Coefficients of each basis function as a polynomial on each element."""
    d = s.p - (kind == "D")
    y = (np.arange(d + 1) + 0.5) / (d + 1)
    br = s.breaks
    x = (br[:-1, None] + np.diff(br)[:, None] * y).ravel()
    V = getattr(s, kind)(x).toarray().reshape(len(br) - 1, d + 1, -1)
    return np.linalg.solve(np.vander(y, increasing=True)[None], V)


class Lines:
    """Field-line map by RK4 in t, for many lines at once."""

    def __init__(self, c, b, steps=64):
        s, self.steps = c.s, steps
        shapes = [(s[0].n, s[1].nd, s[2].nd), (s[0].nd, s[1].n, s[2].nd), (s[0].nd, s[1].nd, s[2].n)]
        parts = [x.reshape(q) for x, q in zip(np.split(b, np.cumsum([np.prod(q) for q in shapes])[:-1]), shapes)]
        t = np.arange(2 * steps) / (2 * steps)
        self.nu, self.nv = len(s[0].breaks) - 1, len(s[2].breaks) - 1
        self.tab = []
        for x, kinds in zip(parts, ("BDD", "DBD", "DDB")):
            T = getattr(s[1], kinds[1])(t).toarray()
            self.tab.append(np.einsum("aiu,tk,ukv,bjv->tabij", cell_polys(s[0], kinds[0]), T, x, cell_polys(s[2], kinds[2]), optimize=True))

    def slope(self, k, u, v):
        u, v = np.clip(u, 0, 1) * self.nu, (v % 1) * self.nv
        a, b = np.minimum(u.astype(int), self.nu - 1), np.minimum(v.astype(int), self.nv - 1)
        u, v = u - a, v - b
        out = []
        for T in self.tab:
            q = T[k % (2 * self.steps), a, b]
            r = q[:, -1]
            for i in range(q.shape[1] - 2, -1, -1):
                r = r * u[:, None] + q[:, i]
            z = r[:, -1]
            for j in range(r.shape[1] - 2, -1, -1):
                z = z * v + r[:, j]
            out.append(z)
        return out[0] / out[1], out[2] / out[1]

    def run(self, u, v, turns):
        """Positions (u, v) after 0, 1, ..., turns toroidal turns; v unwrapped."""
        u, v, H = np.array(u, float), np.array(v, float), 1 / self.steps
        out = [(u, v)]
        for _ in range(turns):
            for j in range(self.steps):
                k1 = self.slope(2 * j, u, v)
                k2 = self.slope(2 * j + 1, u + H / 2 * k1[0], v + H / 2 * k1[1])
                k3 = self.slope(2 * j + 1, u + H / 2 * k2[0], v + H / 2 * k2[1])
                k4 = self.slope(2 * j + 2, u + H * k3[0], v + H * k3[1])
                u = u + H / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                v = v + H / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            out.append((u, v))
        return np.array(out)


def main(frames=90, turns=450):
    """Writes chaos.gif: crossings of the plane phi = 0, turn after turn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    cases = [(0.0, "Symmetric wall: every line stays on its surface"),
             (0.05, "5 % ripple: islands where q = 3 and q = 4"),
             (0.15, "15 % ripple: the islands drown in chaos")]
    cols = ("#333333", "#0072B2", "#D55E00")
    u0 = np.linspace(0.01, 0.99, 60)
    place = lambda u, v: INNER(v % 1) * (1 - u[..., None]) + OUTER(v % 1) * u[..., None]
    runs, gaps = [], []
    for eps, _ in cases:
        c, b, info = solve(eps)
        L = Lines(c, b)
        runs.append(L.run(u0, 0 * u0, turns))
        gap = (OUTER(0.0) - INNER(0.0))[0] * (1 + eps)      # metres across the gap
        o = L.run([0.45, 0.45 + 1e-6 / gap], [0, 0], turns)
        # true distance: u is stretched by the ripple at phi = 0
        k = 1 + eps * np.cos(6 * np.pi * o[:, 1])
        x = place(o[:, 0] * k, o[:, 1])
        gaps.append(np.linalg.norm(x[:, 1] - x[:, 0], axis=-1))
        print(f"ripple {eps:.0%}: {info}; distance of lines 1 um apart after 50 and 200 turns, largest so far: {gaps[-1][:51].max():.2g}, {gaps[-1][:201].max():.2g} m")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(6, 10.4), dpi=100)
    axes = [fig.add_axes([0.13, y, 0.83, 0.195]) for y in (0.765, 0.525, 0.285)]
    sc = []
    for a, (_, text) in zip(axes, cases):
        a.set(xlim=(-180, 180), ylim=(0, 1), yticks=[0, 1], yticklabels=["plasma", "wall"], xticks=[-180, -90, 0, 90, 180])
        a.set_title(text, loc="left", fontsize=11)
        sc.append(a.scatter([], [], c=[], s=2.2, lw=0, cmap="viridis", vmin=0, vmax=1))
    for a in axes[:2]:
        a.set_xticklabels([])
    axes[2].set_xlabel("Poloidal angle (degrees); colour = starting depth")
    d = fig.add_axes([0.13, 0.055, 0.83, 0.155])
    d.set(xlim=(0, turns), ylim=(3e-7, 2e4), yscale="log", yticks=[1e-6, 1e-3, 1], yticklabels=["1 µm", "1 mm", "1 m"], xlabel="Turns round the torus")
    d.set_title("Distance between two lines that start 1 µm apart", loc="left", fontsize=11)
    d.minorticks_off()
    ln = [d.plot([], [], color=q, lw=1.1, label=f"{e:.0%}")[0] for q, (e, _) in zip(cols, cases)]
    d.legend(frameon=False, ncols=3, loc="upper left", fontsize=10, borderaxespad=0.1)

    def draw(j):
        n = max(2, int(round(turns * min(1, (j + 1) / (frames - 15)) ** 1.5)))    # the last frames hold still
        for s, o in zip(sc, runs):
            s.set_offsets(np.c_[((o[:n, 1] + 0.5) % 1 - 0.5).ravel() * 360, o[:n, 0].ravel()])
            s.set_array(np.tile(u0, n))
        for l, g in zip(ln, gaps):
            l.set_data(np.arange(n), np.maximum(g[:n], 1e-8))

    draw(frames - 1)
    fig.savefig("chaos.png", dpi=150)
    FuncAnimation(fig, draw, frames=frames).save("chaos.gif", PillowWriter(fps=12))


if __name__ == "__main__":
    main()
