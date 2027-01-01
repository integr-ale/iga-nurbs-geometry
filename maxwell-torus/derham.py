"""Spline de Rham complex on a mapped box, for Maxwell problems.

    V0 --grad--> V1 --curl--> V2 --div--> V3

V0 is a tensor product of B-splines B of degree p. Each derivative lowers the
degree by one in its own direction, so V1, V2, V3 mix B with the splines D of
degree p-1. With D normalised to unit integral, grad, curl and div act on the
coefficients as matrices with entries 0, 1, -1: they know the topology of the
domain and nothing of its shape. The shape enters only in the mass matrices.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import BSpline


class Splines:
    """Univariate splines of degree p on [0, 1], clamped or periodic.

    breaks: element boundaries from 0 to 1.  mult: {break: knot multiplicity},
    1 where not given, for breaks at which the geometry itself is less smooth.
    """

    def __init__(self, p, breaks, periodic=False, mult=None):
        self.p, self.periodic = p, periodic
        self.breaks = np.asarray(breaks, float)
        m = np.ones(len(self.breaks), int)
        for x, k in (mult or {}).items():
            m[np.argmin(abs(self.breaks - x))] = k
        if periodic:
            tau = np.repeat(self.breaks[:-1], m[:-1])
            self.n = self.nd = N = len(tau)
            if N <= p:
                raise ValueError("too few elements for a periodic spline")
            i = np.arange(-p, N + p + 1)
            self.T = tau[i % N] + i // N            # T[0] is the knot of index -p
        else:
            m[0] = m[-1] = p + 1
            self.T = np.repeat(self.breaks, m)
            self.n = len(self.T) - p - 1
            self.nd = self.n - 1
        d = sp.identity(self.n, format="csr")
        if periodic:
            self.d = (d - sp.csr_matrix((np.ones(N), (np.arange(N), (np.arange(N) - 1) % N)), (N, N))).tocsr()
        else:
            self.d = (d[1:] - d[:-1]).tocsr()

    def B(self, x):
        """Values of the degree p basis, one row per point."""
        M = BSpline.design_matrix(x, self.T, self.p).tocsr()
        return self._wrap(M, self.p) if self.periodic else M

    def D(self, x):
        """Values of the degree p-1 basis, each function of unit integral."""
        p, T = self.p, self.T[1:-1]
        M = BSpline.design_matrix(x, T, p - 1).tocsr() @ sp.diags(p / (T[p:] - T[:-p]))
        return self._wrap(M, p - 1) if self.periodic else M.tocsr()

    def _wrap(self, M, q):
        k = M.shape[1]
        W = sp.csr_matrix((np.ones(k), (np.arange(k), np.arange(-q, k - q) % self.n)), (k, self.n))
        return (M @ W).tocsr()

    def quadrature(self, nq):
        x, w = np.polynomial.legendre.leggauss(nq)
        a, h = self.breaks[:-1, None], np.diff(self.breaks)[:, None]
        return (a + h * (x + 1) / 2).ravel(), (h * w / 2).ravel()


def kron3(a, b, c):
    return sp.kron(a, sp.kron(b, c), format="csr")


class DeRham:
    """The complex on the image of geometry: [0,1]^3 -> R^3.

    splines: three Splines.  geometry(x0, x1, x2) returns the points and the
    Jacobian matrices on the tensor grid, of shapes (n0,n1,n2,3) and (...,3,3).
    """

    def __init__(self, splines, geometry, nq=None):
        self.s, self.geometry = splines, geometry
        s = splines
        I = [sp.identity(a.n, format="csr") for a in s]
        J = [sp.identity(a.nd, format="csr") for a in s]
        d = [a.d for a in s]
        self.grad = sp.vstack([kron3(d[0], I[1], I[2]), kron3(I[0], d[1], I[2]), kron3(I[0], I[1], d[2])]).tocsr()
        self.curl = sp.bmat([
            [None, -kron3(I[0], J[1], d[2]), kron3(I[0], d[1], J[2])],
            [kron3(J[0], I[1], d[2]), None, -kron3(d[0], I[1], J[2])],
            [-kron3(J[0], d[1], I[2]), kron3(d[0], J[1], I[2]), None]]).tocsr()
        self.div = sp.hstack([kron3(d[0], J[1], J[2]), kron3(J[0], d[1], J[2]), kron3(J[0], J[1], d[2])]).tocsr()

        q = [a.quadrature(nq or a.p + 1) for a in s]
        self.x = [a[0] for a in q]
        _, DF = geometry(*self.x)
        self.DF = DF.reshape(-1, 3, 3)
        self.detJ = np.linalg.det(self.DF)
        if self.detJ.min() <= 0:
            raise ValueError("the geometry map folds or reverses orientation")
        self.w = np.einsum("i,j,k->ijk", *[a[1] for a in q]).ravel()
        self.metric = np.einsum("qki,qkj->qij", self.DF, self.DF)

    # Basis functions: component i of a 1-form is D along i and B across it,
    # component i of a 2-form is B along i and D across it.
    def basis(self, k, pts):
        B, D = [a.B(x) for a, x in zip(self.s, pts)], [a.D(x) for a, x in zip(self.s, pts)]
        if k == 0:
            return [kron3(*B)]
        if k == 1:
            return [kron3(*[D[j] if j == i else B[j] for j in range(3)]) for i in range(3)]
        if k == 2:
            return [kron3(*[B[j] if j == i else D[j] for j in range(3)]) for i in range(3)]
        return [kron3(*D)]

    def mass(self, k):
        """L2 inner product of the physical fields, pulled back to the box."""
        w, J = self.w, self.detJ
        if k == 0:
            W = (w * J)[:, None, None]
        elif k == 1:
            W = (w * J)[:, None, None] * np.linalg.inv(self.metric)
        elif k == 2:
            W = (w / J)[:, None, None] * self.metric
        else:
            W = (w / J)[:, None, None]
        return weighted(self.basis(k, self.x), W)

    def interior(self, k):
        """Indices of the coefficients left free by a perfectly conducting wall:
        zero trace for k=0, zero tangential part for k=1, zero normal for k=2."""
        comps = {0: [()], 1: [(0,), (1,), (2,)], 2: [(1, 2), (0, 2), (0, 1)]}[k]
        out, start = [], 0
        for D in comps:                            # directions in which it is a D spline
            shape = [a.nd if i in D else a.n for i, a in enumerate(self.s)]
            keep = np.zeros(shape, bool)
            keep[tuple(slice(None) if (i in D or a.periodic) else slice(1, -1) for i, a in enumerate(self.s))] = True
            out.append(start + np.flatnonzero(keep))
            start += keep.size
        return np.concatenate(out)

    def cocycle(self, i):
        """Coefficients of the constant 1-form dx_i: closed always, and not a
        gradient when direction i is periodic."""
        c = []
        for j in range(3):
            shape = [a.nd if l == j else a.n for l, a in enumerate(self.s)]
            v = np.zeros(shape)
            if j == i:
                a = self.s[i]
                T = self.s[i].T[1:-1]
                g = ((T[a.p:] - T[:-a.p]) / a.p)
                g = g[a.p - 1:] if a.periodic else g    # drop the repeated periodic images
                v += g.reshape([-1 if l == i else 1 for l in range(3)])
            c.append(v.ravel())
        return np.concatenate(c)

    def field(self, h, pts):
        """Cartesian vectors of the 1-form h on a tensor grid of parameters."""
        X, DF = self.geometry(*pts)
        bs = self.basis(1, pts)
        sizes = np.cumsum([B.shape[1] for B in bs])[:-1]
        v = np.stack([B @ c for B, c in zip(bs, np.split(h, sizes))], -1).reshape(X.shape)
        return X, np.einsum("...ji,...j->...i", np.linalg.inv(DF), v)


def weighted(bs, W):
    """Block matrix of sum_q Bi(q)^T W_ij(q) Bj(q)."""
    n = len(bs)
    blocks = [[bs[i].T @ bs[j].multiply(W[:, i, j][:, None]).tocsr() if j >= i else None
               for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i):
            blocks[i][j] = blocks[j][i].T
    return sp.bmat(blocks).tocsr()


def betti(c, wall=False):
    """Betti numbers from the ranks of the three incidence matrices. wall=True
    takes the complex with vanishing traces (relative cohomology)."""
    d = [c.grad, c.curl, c.div]
    if wall:
        keep = [c.interior(k) for k in range(3)] + [np.arange(c.div.shape[0])]
        d = [m[keep[i + 1]][:, keep[i]] for i, m in enumerate(d)]
    dims = [m.shape[1] for m in d] + [d[2].shape[0]]
    r = [0] + [int(np.linalg.matrix_rank(m.toarray())) for m in d] + [0]
    return tuple(dims[k] - r[k + 1] - r[k] for k in range(4))


def harmonic(c, i, M1=None):
    """Harmonic 1-form in the class of dx_i: curl-free exactly, divergence-free
    and tangent to the boundary weakly. Hodge: remove the gradient part."""
    M1 = c.mass(1) if M1 is None else M1
    z = c.cocycle(i)
    K = (c.grad.T @ M1 @ c.grad).tocsc()[1:, 1:]   # the constant is fixed by psi_0 = 0
    psi = np.r_[0, spla.spsolve(K, (c.grad.T @ (M1 @ z))[1:])]
    return z - c.grad @ psi


def cavity_matrices(c):
    """curl curl E = k^2 E with E x n = 0: stiffness, mass and free indices."""
    M1, free = c.mass(1), c.interior(1)
    K = c.curl.T @ c.mass(2) @ c.curl
    return K[free][:, free].tocsc(), M1[free][:, free].tocsc(), free


def cavity_modes(c, sigma, k):
    """The k modes with k^2 nearest sigma (shift and invert)."""
    K, M, free = cavity_matrices(c)
    val, vec = spla.eigsh(K, k=k, M=M, sigma=sigma)
    o = np.argsort(val)
    full = np.zeros((c.curl.shape[1], k))
    full[free] = vec[:, o]
    return val[o], full
