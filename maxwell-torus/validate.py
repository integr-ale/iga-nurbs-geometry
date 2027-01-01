"""Checks the solver against exact results on a torus with square section
(radii 1 and 2, height 1). Writes validation.png."""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from derham import betti, cavity_matrices, cavity_modes, harmonic, kron3, weighted
from exact import coaxial_spectrum
from geometry import d_chamber, d_curve, rectangle, shell, torus

SQUARE = rectangle(1, 2, 1)
TINY = 1e-6


def harmonic_error(p, nt):
    """Relative L2 error of the harmonic field against phi_hat / (2 pi R)."""
    c = torus(SQUARE, p, 2, nt, 2)
    x = [a.quadrature(p + 3) for a in c.s]
    X, H = c.field(harmonic(c, 1), [a[0] for a in x])
    R2 = X[..., 0]**2 + X[..., 1]**2
    exact = np.stack([-X[..., 1] / R2, X[..., 0] / R2, 0 * R2], -1) / (2 * np.pi)
    _, DF = c.geometry(*[a[0] for a in x])
    w = np.einsum("i,j,k->ijk", *[a[1] for a in x]) * np.linalg.det(DF)
    return np.sqrt((w * ((H - exact)**2).sum(-1)).sum() / (w * (exact**2).sum(-1)).sum())


def mode_error(p, n, name="TE11"):
    """Error of k^2 for a mode, matched by its place in the sorted spectrum: the
    nearest value would be a neighbouring mode when the mesh is coarse."""
    exact = coaxial_spectrum(1, 2, 1, 30)
    at = [i for i, (_, s) in enumerate(exact) if s == name][:2]
    val, _ = cavity_modes(torus(SQUARE, p, n, 4 * n, n), 10.0, 12)
    return abs(val[val > 1][at] / exact[at[0]][0] - 1).max()


def same_degree_spectrum(c):
    """What goes wrong without the complex: the same B-splines for all three
    components of E. Same mesh, same curl-curl form, same boundary condition."""
    B, D = [a.B(x) for a, x in zip(c.s, c.x)], [a.D(x) @ a.d for a, x in zip(c.s, c.x)]
    N, d = kron3(*B), [kron3(*[D[j] if j == i else B[j] for j in range(3)]) for i in range(3)]
    Z = sp.csr_matrix(N.shape)
    curl = [sp.hstack(r).tocsr() for r in ([Z, -d[2], d[1]], [d[2], Z, -d[0]], [-d[1], d[0], Z])]
    W1 = (c.w * c.detJ)[:, None, None] * np.linalg.inv(c.metric)
    W2 = (c.w / c.detJ)[:, None, None] * c.metric
    M = weighted([N, N, N], W1)
    K = sum(curl[i].T @ curl[j].multiply(W2[:, i, j][:, None]).tocsr() for i in range(3) for j in range(3))
    shape, free = [a.n for a in c.s], []
    for i in range(3):
        keep = np.zeros(shape, bool)
        keep[tuple(slice(None) if (j == i or a.periodic) else slice(1, -1) for j, a in enumerate(c.s))] = True
        free.append(i * keep.size + np.flatnonzero(keep))
    f = np.concatenate(free)
    return la.eigh(K[f][:, f].toarray(), M[f][:, f].toarray(), eigvals_only=True)


def main():
    print("Betti numbers, from integer matrices (absolute | conducting wall)")
    hollow = shell(d_curve(6.2, 2.0, 1.7, 0.33), d_curve(6.2, 2.5, 1.7, 0.33))
    for name, c in [("solid torus, square", torus(SQUARE, 2, 2, 4, 2)),
                    ("solid torus, D", torus(d_chamber(), 3, 2, 4, 2)),
                    ("plasma-wall gap", torus(hollow, 2, 1, 4, 16, True))]:
        assert abs(c.curl @ c.grad).max() == 0 and abs(c.div @ c.curl).max() == 0
        print(f"  {name:20s} {betti(c)} | {betti(c, True)}")

    ps, nts, ns = (1, 2, 3), (8, 16, 32, 64), (2, 3, 4, 6, 8)
    eh = np.array([[harmonic_error(p, n) for n in nts] for p in ps])
    em = np.array([[mode_error(p, n) for n in ns] for p in ps])
    rate = lambda e, n: np.log(e[:, -2] / e[:, -1]) / np.log(n[-1] / n[-2])
    print("1/R field, last observed orders   ", np.round(rate(eh, nts), 2), " expected", ps)
    print("TE11 k^2, last observed orders    ", np.round(rate(em, ns), 2), " expected", [2 * p for p in ps])
    print("  smallest errors", eh[:, -1], em[:, -1])

    top = 16.0
    exact = [k for k, _ in coaxial_spectrum(1, 2, 1, top)]
    c = torus(SQUARE, 2, 3, 16, 3)
    K, M, _ = cavity_matrices(c)
    good = la.eigh(K.toarray(), M.toarray(), eigvals_only=True)
    bad = same_degree_spectrum(c)
    low = lambda e: e[(e > TINY) & (e < top)]
    print(f"kernel {np.sum(good < TINY)}, gradients {len(c.interior(0))}")
    print(f"modes with 0 < k^2 < {top:g}: exact {len(exact)}, complex {len(low(good))}, same degree {len(low(bad))}")
    print("  largest relative error of the complex", np.max(abs(low(good)[:len(exact)] / exact - 1)))
    plot(ps, nts, ns, eh, em, exact, low(good), low(bad), top)


def plot(ps, nts, ns, eh, em, exact, good, bad, top):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for a, n, e, q, lab in ((ax[0], nts, eh, 1, "Elements round the torus"), (ax[1], ns, em, 2, "Elements per side")):
        for p, y, col, m in zip(ps, e, ("#0072B2", "#D55E00", "#333333"), "os^"):
            a.loglog(n, y, color=col, marker=m, label=f"p = {p}")
            g = np.array(n[-2:], float)
            a.loglog(g, y[-1] * (g / g[-1])**(-q * p) * 0.45, color="#777777", lw=1, ls="--",
                     label="slope " + ("p" if q == 1 else "2p") if p == 3 else None)
        a.set_xticks(n, n)
        a.minorticks_off()
        a.set_xlabel(lab)
        a.legend()
    ax[0].set(title="Harmonic field against 1/R", ylabel="Relative L² error")
    ax[1].set(title="Cavity mode TE11 against Bessel roots", ylabel="Relative error of k²")
    for y, e, col in ((2, exact, "#333333"), (1, good, "#0072B2"), (0, bad, "#D55E00")):
        ax[2].plot(e, np.full(len(e), y), "|", ms=26, mew=1.3, color=col)
    ax[2].set_yticks([2, 1, 0], [f"exact\n({len(exact)} modes)", f"spline complex\n({len(good)})", f"same degree\n({len(bad)})"])
    ax[2].set(ylim=(-0.6, 2.6), xlim=(-0.4, top), xlabel="k²", title="Spurious modes without the complex")
    fig.savefig("validation.png", dpi=150)
    return fig


if __name__ == "__main__":
    main()
