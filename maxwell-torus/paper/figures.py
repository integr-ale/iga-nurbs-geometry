"""Figures of the paper: python figures.py folder

The folder is the one used by regimes.py (fields.npz and the four runs). The two
3D pictures, figures/field_lines.png and figures/plasma.png, are screenshots of
the pages in viewer/ and plasma-viewer/.
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from chaos import Lines, solve                                                  # noqa: E402
from derham import Splines                                                      # noqa: E402
from elm_coils import NFP, PHASES, ROWS, coil_path, flux_of, follow, start_points  # noqa: E402
from equilibrium import AXIS, Annulus, psi_norm, radius                         # noqa: E402

BLUE, RED, INK, GREY, COPPER = "#0072B2", "#C2185B", "#222222", "#8A8A8A", "#B8662B"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5, "axes.titlesize": 8.5, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2})


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", dpi=300)
    plt.close(fig)
    print(name, flush=True)


def splines():
    s, x = Splines(3, np.linspace(0, 1, 7)), np.linspace(0, 1, 601)
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 1.9), layout="constrained")
    for a, M, t, k in ((ax[0], s.B(x).toarray(), "Degree 3: the space $V^0$", 4), (ax[1], s.D(x).toarray(), "Degree 2, unit integral: its derivatives", 3)):
        a.plot(x, M, color=GREY, lw=0.8)
        a.plot(x, M[:, k], color=BLUE, lw=2, label=f"$B_{k}$" if a is ax[0] else f"$D_{k}$")
        if a is ax[1]:
            a.plot(x, M[:, k + 1], color=RED, lw=2, ls="--", label=f"$D_{k + 1}$")
        a.set(title=t, xticks=np.linspace(0, 1, 7), xticklabels=["0", "", "", "knots", "", "", "1"])
        a.legend(loc="upper right")
    save(fig, "splines")


def validation():
    from validate import SQUARE, cavity_matrices, harmonic_error, mode_error, same_degree_spectrum
    from exact import coaxial_spectrum
    from geometry import torus
    import scipy.linalg as la
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.35), layout="constrained", width_ratios=(1, 1, 1.25))
    for a, ns, f, q, lab, t in ((ax[0], (8, 16, 32, 64), harmonic_error, 1, "elements round the torus", "Field against $1/R$"),
                                (ax[1], (2, 3, 4, 6, 8), mode_error, 2, "elements per side", "$k^2$ of TE$_{11}$")):
        for p, col, m in zip((1, 2, 3), (BLUE, RED, INK), "os^"):
            y = [f(p, n) for n in ns]
            a.loglog(ns, y, color=col, marker=m, ms=3.5)
            a.annotate(f"$p={p}$", (ns[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=col, fontsize=8, annotation_clip=False)
        a.set_xticks(ns, ns)
        a.minorticks_off()
        a.set(xlabel=lab, title=t)
    ax[0].set_ylabel("relative error")
    exact = [k for k, _ in coaxial_spectrum(1, 2, 1, 16)]
    c = torus(SQUARE, 2, 3, 16, 3)
    K, M, _ = cavity_matrices(c)
    low = lambda e: e[(e > 1e-6) & (e < 16)]
    good, bad = low(la.eigh(K.toarray(), M.toarray(), eigvals_only=True)), low(same_degree_spectrum(c))
    for y, e, col in ((2, exact, INK), (1, good, BLUE), (0, bad, RED)):
        ax[2].plot(e, np.full(len(e), y), "|", ms=17, mew=0.8, color=col)
    ax[2].set_yticks([2, 1, 0], [f"exact ({len(exact)})", f"complex ({len(good)})", f"same\ndegree ({len(bad)})"])
    ax[2].set(ylim=(-0.5, 2.5), xlabel="$k^2$", title="Spectrum below 16")
    save(fig, "validation")


def ripple():
    fig, ax = plt.subplots(2, 2, figsize=(6.5, 4.3), layout="constrained")
    u0 = np.linspace(0.01, 0.99, 60)
    for a, eps in zip(ax.flat, (0, 0.05, 0.15)):
        c, b, _ = solve(eps)
        o = Lines(c, b).run(u0, 0 * u0, 450)
        x = ((o[:, 1] + 0.5) % 1 - 0.5) * 360
        a.scatter(x.ravel(), o[:, 0].ravel(), c=np.tile(u0, len(o)), s=0.5, lw=0, cmap="viridis", rasterized=True)
        a.set(xlim=(-180, 180), ylim=(0, 1), yticks=[0, 1], yticklabels=["plasma", "wall"], xticks=[-180, -90, 0, 90, 180],
              xlabel="poloidal angle (degrees)", title=rf"$\varepsilon = {eps}$" + ("" if eps else " (symmetric)"))
    # measured widths of the q = 3 island, from the locked range of starting points
    e = np.array([0.0025, 0.005, 0.01, 0.02, 0.04])
    w = np.array([0.067, 0.098, 0.134, 0.183, 0.249])
    a = ax[1, 1]
    a.loglog(e, w, "o", color=RED, ms=4, label="measured")
    a.loglog(e, w[0] * np.sqrt(e / e[0]), color=INK, lw=1, ls="--", label=r"$\propto\sqrt{\varepsilon}$")
    a.set_xticks(e, e)
    a.set_yticks([0.07, 0.1, 0.15, 0.25], [0.07, 0.1, 0.15, 0.25])
    a.minorticks_off()
    a.set(xlabel=r"ripple $\varepsilon$", title="Width of the $q=3$ island (fraction of the gap)")
    a.legend(loc="upper left")
    save(fig, "ripple")


def machine():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.5), layout="constrained", width_ratios=(1, 1.55))
    R, Z = np.meshgrid(np.linspace(3.6, 8.9, 400), np.linspace(-4.6, 3.9, 500))
    s = psi_norm(R, Z)
    a.contour(R, Z, np.where(Z < -3.55, np.nan, s), np.arange(0.1, 1, 0.1), colors=GREY, linewidths=0.5)
    th = np.linspace(0, 2 * np.pi, 500)
    r = radius(0.9999, th)
    a.plot(AXIS[0] + r * np.cos(th), AXIS[1] + r * np.sin(th), color=RED, lw=1.3)
    w = Annulus()(np.array([0.0, 1.0]), np.linspace(0, 1, 400))
    a.plot(w[0][0], w[1][0], color=BLUE, lw=1, ls="--")
    a.plot(w[0][1], w[1][1], color=BLUE, lw=1)
    for name, (_, _, lo, hi) in ROWS.items():
        a.plot([lo[0], hi[0]], [lo[1], hi[1]], color=COPPER, lw=3, solid_capstyle="butt")
    a.set_aspect("equal")
    a.set(xlabel="$R$ (m)", ylabel="$Z$ (m)", title="Cross-section")
    a.text(6.35, 0.1, "plasma", ha="center")
    a.annotate("coils", (8.66, 0.9), xytext=(8.95, 3.2), arrowprops=dict(arrowstyle="-", lw=0.5), ha="center", annotation_clip=False)
    a.annotate("X-point", (5.46, -3.72), xytext=(7.1, -4.1), arrowprops=dict(arrowstyle="-", lw=0.5), ha="center")
    cm = plt.get_cmap("RdBu_r")
    for name in ROWS:
        c0, span, lo, hi = ROWS[name]
        for j in range(9):
            c = c0 + 40 * j
            i = np.cos(3 * np.radians(c - PHASES[name]))
            for k in (0, -360):
                b.add_patch(plt.Rectangle((c - span / 2 + k, lo[1]), span, hi[1] - lo[1], fc=cm(0.5 + 0.42 * i), ec=INK, lw=0.6))
    b.set(xlim=(0, 360), ylim=(-3.3, 3.3), xticks=range(0, 361, 60), xlabel="toroidal angle (degrees)", ylabel="$Z$ (m)", title="Current in the 27 coils, unrolled")
    m = plt.cm.ScalarMappable(plt.Normalize(-1 / 0.84, 1 / 0.84), cm)
    fig.colorbar(m, ax=b, label="fraction of the peak current", ticks=[-1, 0, 1], shrink=0.7)
    save(fig, "machine")


class Section:
    section = Annulus()


def edge(folder):
    z = np.load(folder / "fields.npz")
    lv = np.linspace(0.6, 0.999, 190)
    u = start_points(Section, lv)
    o, life, _ = follow(z["eq"], z["coil"], 45e3, u, 0 * u, NFP * 130, 1, 24)
    o = o[::3]
    s = flux_of(Section, o[:, 0], o[:, 1])
    x = ((o[:, 1] + 0.5) % 1 - 0.5) * 360
    gone = life < 130 * NFP * 24
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.2), layout="constrained", width_ratios=(1.35, 1))
    a.plot(x[:, ~gone], s[:, ~gone], ".", ms=1.5, mew=0, color="#3B6A85", rasterized=True)
    a.plot(x[:, gone], s[:, gone], ".", ms=2.2, mew=0, color=RED, rasterized=True)
    a.set(xlim=(-180, 180), ylim=(0.6, 1.0), xticks=[-180, -90, 0, 90, 180], xlabel="poloidal angle (degrees)", ylabel=r"normalised flux $\psi_N$",
          title="Crossings at 45 kAt; red lines reach the wall")
    d = json.loads((HERE.parent / "viewer" / "data.json").read_text())[1:]
    lv = np.linspace(0.6, 0.998, 80)
    cm = plt.get_cmap("plasma")
    for r in d[1:]:
        i = np.argmax(np.array(r["profile"]) > 0.5)
        b.plot(lv, 100 * np.array(r["profile"]), color=cm(0.85 - r["kA"] / 115), lw=1.1, label=f"{r['kA']} kAt")
    b.set(xlim=(0.75, 1), ylim=(0, 103), xlabel=r"starting surface $\psi_N$", title="Lines lost within 300 turns (%)")
    b.legend(loc="upper left", handlelength=1.4)
    save(fig, "edge")


def plasma(folder):
    sec = Annulus()
    u, v = np.linspace(0, 1, 120), np.linspace(0, 1, 800)
    R, Z = sec(u, v)[:2]
    names = [("quiet", "Quiet"), ("turbulent", "Turbulent"), ("hot", "Hot"), ("coils", "Hot + coils")]
    fig = plt.figure(figsize=(6.5, 4.6), layout="constrained")
    g = fig.add_gridspec(2, 4, height_ratios=(2.1, 1))
    low = fig.add_subplot(g[1, :2]), fig.add_subplot(g[1, 2:])
    from types import SimpleNamespace
    U, V = np.meshgrid(u, v[:-1], indexing="ij")
    psi, r = flux_of(SimpleNamespace(section=sec), U, V), sec(u, v[:-1])
    J = r[2] * r[5] - r[3] * r[4]
    bins = np.linspace(0.45, 1.1, 27)
    for i, ((k, t), col, ls) in enumerate(zip(names, (GREY, RED, BLUE, COPPER), ("-", "-", "-", "--"))):
        z = np.load(folder / f"{k}.npz")
        n = z["n"]
        su, sv = Splines(2, np.linspace(0, 1, n.shape[2] - 1)), Splines(2, np.linspace(0, 1, n.shape[3] + 1), True)
        a = fig.add_subplot(g[0, i])
        im = a.pcolormesh(R, Z, su.B(u) @ n[60][0] @ sv.B(v % 1).T / float(z["inner"]), cmap="magma", vmin=0, vmax=1, shading="gouraud", rasterized=True)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(t, loc="center")
        st = z["stats"][-96:]
        low[0].plot(np.arange(96) * 0.125, st[:, 1], color=col, ls=ls, label=t)
        m = su.B(u) @ z["mean"] @ sv.B(v[:-1]).T
        low[1].plot((bins[1:] + bins[:-1]) / 2, [np.average(m[(psi >= p) & (psi < q)], weights=J[(psi >= p) & (psi < q)]) for p, q in zip(bins, bins[1:])], color=col, ls=ls, label=t)
    fig.colorbar(im, ax=fig.axes[2:], label="density / inner value", shrink=0.75, aspect=25)
    low[0].set(yscale="log", ylim=(1e-4, 1), xlabel=r"time ($a/c_s$)", title="Outward flux carried by the flow")
    low[1].set(xlabel=r"normalised flux $\psi_N$", title="Mean density", xlim=(0.45, 1.1), ylim=(0, None))
    low[1].legend(loc="upper right")
    save(fig, "plasma_regimes")


if __name__ == "__main__":
    folder = pathlib.Path(sys.argv[1])
    (HERE / "figures").mkdir(exist_ok=True)
    splines(), machine(), edge(folder), plasma(folder), ripple(), validation()
