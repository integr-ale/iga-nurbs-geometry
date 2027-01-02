"""Turbulent plasma at the edge: density n and electric potential phi in 3D.

    dn/dt + c {phi, n}             = s_par d_par^2 (n - phi) + g d_Z (phi - n) + chi d_par^2 n + D lap n
    rho^2 (dw/dt + c {phi, w})     = s_par d_par^2 (n - phi) - g d_Z n         + nu rho^2 lap w,   w = lap phi

n is the logarithm-like density (fluctuation scale: 1), phi is e Phi / T. The
bracket carries everything with the E x B flow. Lengths are in metres, time in
a / c_s (minor radius over sound speed). This is the two-field drift-resistive
(Hasegawa-Wakatani) model with toroidal curvature: constant temperature, cold
ions, electrostatic. rho, the ion scale, is enlarged so that eddies are resolved.

Space: C^1 quadratic splines in the poloidal plane, on the annulus of the X-point
equilibrium. The bracket in Galerkin form has no metric in it and conserves
energy and enstrophy exactly. Along B, values are followed along the true field
lines to the neighbouring plane, so islands, chaos and open lines need no special
coordinates. The stiff part is solved implicitly, one toroidal harmonic at a time.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit, prange

from derham import Splines
from elm_coils import PERIOD, _slope
from equilibrium import R0, Annulus

CS, MINOR = 2.0, 2.0


@njit(cache=True)
def _march(T, k0, dk, h, u, v):
    """One RK4 step of length h in toroidal parameter; points past a wall stop there."""
    n2 = T.shape[0]
    a, b = np.empty_like(u), np.empty_like(v)
    for q in range(len(u)):
        x, y = u[q], v[q]
        k1 = _slope(T, k0 % n2, x, y)
        k2 = _slope(T, (k0 + dk) % n2, min(max(x + h / 2 * k1[0], 0.0), 1.0), y + h / 2 * k1[1])
        k3 = _slope(T, (k0 + dk) % n2, min(max(x + h / 2 * k2[0], 0.0), 1.0), y + h / 2 * k2[1])
        k4 = _slope(T, (k0 + 2 * dk) % n2, min(max(x + h * k3[0], 0.0), 1.0), y + h * k3[1])
        a[q] = min(max(x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]), 0.0), 1.0)
        b[q] = y + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return a, b


@njit(parallel=True, cache=True, fastmath=True)
def brackets(phi, f, g, Bu, Gu, iu, Bv, Gv, iv, w):
    """Galerkin {phi, f} and {phi, g}: integrals of psi (phi_u f_v - phi_v f_u)."""
    P, n0, n1 = phi.shape
    out = np.zeros((2, P, n0, n1))
    cu, q, l = Bu.shape
    cv = Bv.shape[0]
    for p in prange(P):
        F = (phi[p], f[p], g[p])
        s, su, t = np.empty((3, q, l)), np.empty((3, q, l)), np.empty((2, q, l))
        for a in range(cu):
            for b in range(cv):
                for m in range(3):
                    for i in range(q):
                        for j in range(l):
                            x = y = 0.0
                            for k in range(l):
                                c = F[m][iu[a, k], iv[b, j]]
                                x += Bu[a, i, k] * c
                                y += Gu[a, i, k] * c
                            s[m, i, j], su[m, i, j] = x, y
                for i in range(q):
                    for j in range(l):
                        t[0, i, j] = t[1, i, j] = 0.0
                    for r in range(q):
                        d = np.zeros((3, 2))
                        for m in range(3):
                            for j in range(l):
                                d[m, 0] += su[m, i, j] * Bv[b, r, j]
                                d[m, 1] += s[m, i, j] * Gv[b, r, j]
                        for m in range(2):
                            z = w[a, i] * w[cu + b, r] * (d[0, 0] * d[m + 1, 1] - d[0, 1] * d[m + 1, 0])
                            for j in range(l):
                                t[m, i, j] += z * Bv[b, r, j]
                for m in range(2):
                    for i in range(q):
                        for k in range(l):
                            for j in range(l):
                                out[m, p, iu[a, k], iv[b, j]] += Bu[a, i, k] * t[m, i, j]
    return out


def _local(s, nq):
    """Values and derivatives of the splines alive on each element."""
    x, _ = s.quadrature(nq)
    B, G = s.B(x).toarray(), (s.D(x) @ s.d).toarray()
    c = len(s.breaks) - 1
    B, G = B.reshape(c, nq, -1), G.reshape(c, nq, -1)
    idx = np.array([np.flatnonzero(abs(B[i]).sum(0) > 0) for i in range(c)])
    pick = lambda A: np.stack([A[i][:, idx[i]] for i in range(c)])
    return pick(B), pick(G), idx


class Plasma:
    def __init__(self, Teq, nu=40, nv=256, planes=12, rho=0.03, sigma=500.0, chi=40.0, D=2e-3, visc=2e-3, dt=0.05,
                 inner=2.0, section=None, drive=1.0):
        self.section = section or Annulus()
        self.dt, self.planes, self.rho, self.inner, self.sigma, self.chi = dt, planes, rho, inner, sigma, chi
        self.c = rho * CS
        self.g = drive * 2 * self.c / R0
        su, sv = self.s = Splines(2, np.linspace(0, 1, nu + 1)), Splines(2, np.linspace(0, 1, nv + 1), True)
        self.shape = su.n, sv.n
        (u, wu), (v, wv) = su.quadrature(3), sv.quadrature(3)
        self.loc = (*_local(su, 3), *_local(sv, 3))
        self.w = np.vstack([wu.reshape(-1, 3), wv.reshape(-1, 3)])
        R, Z, Ru, Rv, Zu, Zv = self.section(u, v)
        J, w = Ru * Zv - Rv * Zu, np.outer(wu, wv)
        Bu, Bv, Gu, Gv = su.B(u), sv.B(v), su.D(u) @ su.d, sv.D(v) @ sv.d
        N, Nu, Nv = sp.kron(Bu, Bv).tocsr(), sp.kron(Gu, Bv).tocsr(), sp.kron(Bu, Gv).tocsr()
        m = lambda a, b, x: (a.T @ b.multiply((w * x).reshape(-1, 1)).tocsr()).tocsr()
        off = -(Ru * Rv + Zu * Zv) / J
        # dissipation is ten times larger in a thin layer at each wall
        layer = lambda x: 1 + 9 * (np.exp(-(x / 0.07)**2) + np.exp(-((1 - x) / 0.07)**2))
        h = layer(u)[:, None]
        self.Kd = m(Nu, Nu, h * (Rv**2 + Zv**2) / J) + m(Nu, Nv, h * off) + m(Nv, Nu, h * off) + m(Nv, Nv, h * (Ru**2 + Zu**2) / J)
        self.M = m(N, N, J)
        self.K = m(Nu, Nu, (Rv**2 + Zv**2) / J) + m(Nu, Nv, off) + m(Nv, Nu, off) + m(Nv, Nv, (Ru**2 + Zu**2) / J)
        # d/dZ = (R_u d_v - R_v d_u) / J, made exactly skew on functions zero at the walls
        C = m(N, Nv, Ru) - m(N, Nu, Rv)
        self.C = ((C - C.T) / 2).tocsr()
        # coarser quadrature is enough for the parallel gradient
        (uq, wuq), (vq, wvq) = su.quadrature(2), sv.quadrature(2)
        r = self.section(uq, vq)
        self.UV = [x.ravel() for x in np.meshgrid(uq, vq, indexing="ij")]
        dist = PERIOD / planes * r[0].ravel()
        self.W = (np.outer(wuq, wvq) * (r[2] * r[5] - r[3] * r[4])).ravel() / dist**2
        self.Teq = Teq
        fwd, back = self.maps(Teq, 0)
        Pp, Pm = self.at(*fwd), self.at(*back)
        self.P0 = Pp, Pm
        n = su.n * sv.n
        self.free = np.arange(sv.n, n - sv.n)              # both fields are fixed on the walls
        f = self.free
        M, K = self.M[f][:, f], self.K[f][:, f]
        Kd = self.Kd[f][:, f]
        ML = sp.diags(1 / np.asarray(M.sum(1)).ravel())
        hd = sp.diags(np.repeat(layer(np.linspace(0, 1, su.n)[1:-1]), sv.n))
        self.Mlu = spla.splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0)
        self.lu = []
        WW = sp.diags(self.W)
        a = Pp.T @ WW @ Pp + Pm.T @ WW @ Pm
        b = Pm.T @ WW @ Pp                                  # couples plane j to plane j + 1
        KMK = K @ (ML @ hd) @ K
        for k in range(planes // 2 + 1):
            e = np.exp(2j * np.pi * k / planes)
            S = (a - e * b - np.conj(e) * b.T).tocsr()
            if k in (0,) or 2 * k == planes:
                S = S.real
            Sf = S[f][:, f]
            A = sp.bmat([[1.5 / dt * M + D * Kd + (sigma + chi) * Sf, -sigma * Sf],
                         [-sigma * Sf, rho**2 * (1.5 / dt * K + visc * KMK) + sigma * Sf]]).tocsc()
            A = A.astype(np.float32 if A.dtype.kind == "f" else np.complex64)   # half the memory
            # the wall values of n enter through the columns left out
            q = np.r_[np.arange(sv.n), np.arange(n - sv.n, n)]
            bc = ((sigma + chi) * S + D * self.Kd)[f][:, q], (-sigma * S)[f][:, q]
            lu = spla.splu(A, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0)
            self.lu.append((lu, bc))
        self.q = q
        self.extra = None
        self.hist = []

    def maps(self, T, plane):
        """Ends, half a plane away on either side, of the lines through the points."""
        n2 = T.shape[0]                                     # stages per period
        hop = n2 // (2 * self.planes)                       # stages per half plane
        k0 = (2 * plane + 1) * hop
        h = 1 / (2 * self.planes)
        return _march(T, k0, hop // 2, h, *self.UV), _march(T, k0, -(hop // 2), -h, *self.UV)

    def at(self, u, v):
        """Sparse evaluation matrix at scattered points."""
        su, sv = self.s
        A, B = su.B(u).tocsr(), sv.B(v % 1).tocsr()
        k = 3
        col = (A.indices.reshape(-1, k, 1) * sv.n + B.indices.reshape(-1, 1, k)).reshape(-1)
        val = (A.data.reshape(-1, k, 1) * B.data.reshape(-1, 1, k)).reshape(-1)
        return sp.csr_matrix((val, col, np.arange(0, len(val) + 1, k * k)), (len(u), su.n * sv.n))

    def coils(self, T):
        """Switch the perturbed field lines on: kept as a difference, explicit."""
        self.extra = []
        for j in range(self.planes):
            f, b = self.maps(T, j)
            self.extra.append((self.at(*f), self.at(*b)))

    def parallel(self, x):
        """Weak d_par^2 x along the perturbed lines minus that along the smooth ones."""
        out = np.zeros_like(x)
        P = self.planes
        for j in range(P):
            i = (j + 1) % P
            (Ap, Am), (Bp, Bm) = self.extra[j], self.P0
            g1, g0 = self.W * (Ap @ x[i] - Am @ x[j]), self.W * (Bp @ x[i] - Bm @ x[j])
            out[i] -= Ap.T @ g1 - Bp.T @ g0
            out[j] += Am.T @ g1 - Bm.T @ g0
        return out

    def start(self, noise=1e-2, seed=0, shape=None):
        su, sv = self.s
        x = np.linspace(0, 1, su.n)
        self.n = np.repeat((self.inner * (1 - x))[None, :, None], self.planes, 0).repeat(sv.n, 2)
        rng = np.random.default_rng(seed)
        self.n += noise * rng.normal(size=self.n.shape) * np.sin(np.pi * x)[None, :, None]
        self.n[:, 0], self.n[:, -1] = self.inner, 0
        self.phi = np.zeros_like(self.n)
        self.hist, self.t = [], 0.0

    def vorticity(self, phi):
        P = self.planes
        r = -(self.K @ phi.reshape(P, -1).T)[self.free]
        out = np.zeros((P, self.M.shape[0]))
        out[:, self.free] = self.Mlu.solve(r).T
        return out.reshape(phi.shape)

    def explicit(self):
        P = self.planes
        w = self.vorticity(self.phi)
        b = brackets(self.phi, self.n, w, *self.loc, self.w)
        n, phi = self.n.reshape(P, -1), self.phi.reshape(P, -1)
        fn = -self.c * b[0].reshape(P, -1) + self.g * (self.C @ (phi - n).T).T
        fw = -self.c * self.rho**2 * b[1].reshape(P, -1) - self.g * (self.C @ n.T).T
        if self.extra is not None:
            e = self.sigma * self.parallel(n - phi)
            fn += e + self.chi * self.parallel(n)
            fw += e
        return fn, fw

    def step(self):
        """Semi-implicit second order (BDF2 with extrapolation)."""
        if not self.hist:                                   # estimate the state one step earlier
            n0, phi0 = self.n.copy(), self.phi.copy()
            fn, fw = self.explicit()
            flat = lambda x: x.reshape(self.planes, -1)
            self.hist = [(flat(n0).copy(), flat(phi0).copy(), fn, fw)]
            self.step()                                     # covers two thirds of a step
            self.hist = [(flat(2.5 * n0 - 1.5 * self.n), flat(2.5 * phi0 - 1.5 * self.phi), fn, fw)]
            self.n, self.phi, self.t = n0, phi0, self.t - self.dt
        P, f, dt = self.planes, self.free, self.dt
        fn, fw = self.explicit()
        now = (self.n.reshape(P, -1).copy(), self.phi.reshape(P, -1).copy(), fn, fw)
        old = self.hist[0]
        mix = lambda i: 2 * now[i] - 0.5 * old[i]
        ex = lambda i: 2 * now[i] - old[i]
        rn = (self.M @ mix(0).T).T / dt + ex(2)
        rw = self.rho**2 * (self.K @ mix(1).T).T / dt - ex(3)
        rn, rw = np.fft.rfft(rn, axis=0), np.fft.rfft(rw, axis=0)
        wall = np.zeros((P // 2 + 1, len(self.q)))
        wall[0, :self.shape[1]] = self.inner * P
        Mq = self.M[f][:, self.q]
        N, F = np.zeros((P // 2 + 1, self.M.shape[0]), complex), np.zeros((P // 2 + 1, self.M.shape[0]), complex)
        for k, (lu, bc) in enumerate(self.lu):
            a, b = rn[k, f] - bc[0] @ wall[k] - 1.5 / dt * (Mq @ wall[k]), rw[k, f] - bc[1] @ wall[k]
            y = np.r_[a, b]
            x = lu.solve(y.real.astype(np.float32) if 2 * k % P == 0 else y.astype(np.complex64))
            N[k, f], F[k, f] = x[:len(f)], x[len(f):]
            N[k, self.q] = wall[k]
        self.n, self.phi = [np.fft.irfft(x, P, axis=0).reshape(P, *self.shape) for x in (N, F)]
        self.hist = [now]
        self.t += dt

    def flux(self):
        """Particles carried outwards by E x B through each ring of splines,
        per plane: the weak bracket summed over poloidal angle and radius."""
        b = brackets(self.phi, self.n, self.n, *self.loc, self.w)[0].mean(0).sum(1)
        return self.c * np.cumsum(b)
