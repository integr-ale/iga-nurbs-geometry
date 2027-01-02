"""Field of ITER-like ELM coils in the plasma, by the spline complex.

27 window-frame coils, three rows of nine, carry currents I cos(3 (phi_j - s)).
The pattern repeats every 120 degrees, so one third of the torus is enough. The
coils lie outside the domain: there curl B = 0 and div B = 0, and B follows from
the tangential vector potential on the two boundaries, computed by Biot-Savart.

The domain is symmetric although the coils are not. With uniform splines in phi
every matrix is circulant in that direction, and a Fourier transform splits the
3D problem into independent 2D ones, with no approximation.

"Vacuum" means what it means in the literature: the plasma does not respond.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numba import njit, prange

from chaos import cell_polys
from derham import Splines
from equilibrium import LAMBDA, MU0, PSI_AXIS, Annulus, greville, solve_psi, toroidal_F

PERIOD, NFP = 2 * np.pi / 3, 3
# Toroidal centres and spans (degrees): published values. R, Z of the lower and
# upper edges (metres): approximate, shifted with the plasma centred near Z = 0.
ROWS = {"upper": (30.0, 29.4, (8.26, 2.13), (7.74, 2.88)),
        "middle": (26.7, 20.9, (8.66, -1.05), (8.62, 1.29)),
        "lower": (30.0, 30.5, (7.77, -2.88), (8.23, -2.04))}
PHASES = {"upper": 72.0, "middle": 0.0, "lower": 56.0}   # best overlap here; published: 60-86, 0, 34-56


def coil_path(row, j, n=12):
    """Closed polygon of coil j, seen from the plasma always the same way."""
    centre, span, lo, hi = ROWS[row]
    c, h = np.radians(centre + 40 * j), np.radians(span / 2)
    arc = np.linspace(-h, h, n + 1)
    at = lambda e, a: np.c_[e[0] * np.cos(c + a), e[0] * np.sin(c + a), np.full(len(a), e[1])]
    return np.vstack([at(lo, arc), at(hi, -arc), at(lo, arc[:1])])


def segments(row, cosine):
    """Start, end and relative current of all segments of a row."""
    a, b, w = [], [], []
    for j in range(9):
        p = coil_path(row, j)
        phi = np.radians(ROWS[row][0] + 40 * j)
        a.append(p[:-1]); b.append(p[1:])
        w.append(np.full(len(p) - 1, np.cos(3 * phi) if cosine else np.sin(3 * phi)))
    return np.vstack(a), np.vstack(b), np.concatenate(w)


@njit(parallel=True, cache=True)
def biot_savart(x, a, b, w, want_b):
    """A (or B) of straight segments with unit current times w, exactly."""
    out = np.zeros_like(x)
    for q in prange(len(x)):
        for s in range(len(a)):
            e, r1, r2 = b[s] - a[s], x[q] - a[s], x[q] - b[s]
            L, n1, n2 = np.sqrt((e**2).sum()), np.sqrt((r1**2).sum()), np.sqrt((r2**2).sum())
            if want_b:
                k = (n1 + n2) / (n1 * n2 * (n1 * n2 + (r1 * r2).sum()))
                out[q, 0] += w[s] * k * (r1[1] * r2[2] - r1[2] * r2[1])
                out[q, 1] += w[s] * k * (r1[2] * r2[0] - r1[0] * r2[2])
                out[q, 2] += w[s] * k * (r1[0] * r2[1] - r1[1] * r2[0])
            else:
                out[q] += w[s] * np.log((n1 + n2 + L) / (n1 + n2 - L)) * e / L
    return 1e-7 * out


class Model:
    """Spline complex on a third of the annulus; fields as exact 2-forms."""

    def __init__(self, nu=20, nt=24, nv=128, p=3, section=None):
        self.section = section or Annulus()
        self.s = [Splines(p, np.linspace(0, 1, nu + 1)), Splines(p, np.linspace(0, 1, nt + 1), True),
                  Splines(p, np.linspace(0, 1, nv + 1), True)]
        su, st, sv = self.s
        (u, wu), (v, wv) = su.quadrature(p + 1), sv.quadrature(p + 1)
        R, Z, Ru, Rv, Zu, Zv = self.section(u, v)
        J, w = Ru * Zv - Rv * Zu, np.outer(wu, wv)
        Bu, Du, Bv, Dv = su.B(u), su.D(u), sv.B(v), sv.D(v)
        m = lambda l, r, g: (sp.kron(*l).T @ sp.kron(*r).tocsr().multiply((w * g).reshape(-1, 1))).tocsr()
        c = PERIOD
        guu, guv, gvv = Ru**2 + Zu**2, Ru * Rv + Zu * Zv, Rv**2 + Zv**2
        # 2-forms: (B_u D_v) D_t, (D_u D_v) B_t, (D_u B_v) D_t, with det = c R J
        self.M2 = [[m((Bu, Dv), (Bu, Dv), guu / (c * R * J)), m((Bu, Dv), (Du, Bv), guv / (c * R * J))],
                   [None, m((Du, Bv), (Du, Bv), gvv / (c * R * J))]]
        self.M2[1][0] = self.M2[0][1].T
        self.Mt = m((Du, Dv), (Du, Dv), c * R / J)
        t, wt = st.quadrature(p + 1)
        first = lambda b: np.fft.fft((b.T @ b.multiply(wt[:, None])).toarray()[:, 0]).real
        self.mb, self.md = first(st.B(t)), first(st.D(t))
        self.psi = solve_psi(self.section, su, sv)

    def potential_on_boundary(self, seg):
        """Spline coefficients of the tangential A on both walls: interpolation
        across each edge, integrals along it."""
        su, st, sv = self.s
        x, w = np.polynomial.legendre.leggauss(4)
        cells = lambda s: ((s.breaks[:-1, None] + np.diff(s.breaks)[:, None] * (x + 1) / 2), np.diff(s.breaks)[:, None] * w / 2)
        hist = lambda s: np.array([[0.0]]) if s is None else np.einsum("ij,ijk->ik", cells(s)[1], s.D(cells(s)[0].ravel()).toarray().reshape(*cells(s)[0].shape, -1))
        gt, gv = greville(st), greville(sv)
        out = []
        for uu in (0.0, 1.0):
            # along t at fixed v
            tt, wt = cells(st)
            R, Z = [a[0] for a in self.section(np.array([uu]), gv)[:2]]
            ph = PERIOD * tt[..., None]
            X = np.stack([R * np.cos(ph), R * np.sin(ph), Z + 0 * ph], -1)
            A = biot_savart(X.reshape(-1, 3), *seg, False).reshape(X.shape)
            At = PERIOD * R * (-A[..., 0] * np.sin(ph) + A[..., 1] * np.cos(ph))
            e = np.einsum("ij,ijk->ik", wt, At)
            at = np.linalg.solve(hist(st), np.linalg.solve(sv.B(gv).toarray(), e.T).T)
            # along v at fixed t
            vv, wv = cells(sv)
            r = [a[0].reshape(vv.shape) for a in self.section(np.array([uu]), vv.ravel())]
            ph = PERIOD * gt[:, None, None]
            X = np.stack(np.broadcast_arrays(r[0] * np.cos(ph), r[0] * np.sin(ph), r[1]), -1)
            A = biot_savart(X.reshape(-1, 3).copy(), *seg, False).reshape(X.shape)
            Av = (A[..., 0] * np.cos(ph) + A[..., 1] * np.sin(ph)) * r[3] + A[..., 2] * r[5]
            e = np.einsum("jk,ijk->ij", wv, Av)
            av = np.linalg.solve(st.B(gt).toarray(), np.linalg.solve(hist(sv), e.T).T)
            out.append((at, av))
        return out

    def coil_potentials(self):
        """1-forms a[row, cos/sin] for unit current; each is (a_u, a_t, a_v)."""
        su, st, sv = self.s
        bd = [[self.potential_on_boundary(segments(r, c)) for c in (True, False)] for r in ROWS]
        Iu, Jv, Iv = sp.identity(su.n), sp.identity(sv.nd), sp.identity(sv.n)
        Ju, du, dv = sp.identity(su.nd), su.d, sv.d
        nt, n0, n1 = st.n, su.nd * sv.n, su.n * sv.n
        sizes = [n0, n1, su.n * sv.nd]
        lift = np.zeros((6, nt, sum(sizes)), complex)          # boundary data, mode by mode
        for r in range(3):
            for c in range(2):
                for side, uu in ((0, 0), (1, su.n - 1)):
                    at, av = bd[r][c][side]
                    lift[2 * r + c][:, n0 + uu * sv.n:n0 + (uu + 1) * sv.n] = np.fft.fft(at, axis=0)
                    o = n0 + n1 + uu * sv.nd
                    lift[2 * r + c][:, o:o + sv.nd] = np.fft.fft(av, axis=0)
        inner = np.ones(sum(sizes), bool)
        for uu in (0, su.n - 1):
            inner[n0 + uu * sv.n:n0 + (uu + 1) * sv.n] = False
            inner[n0 + n1 + uu * sv.nd:n0 + n1 + (uu + 1) * sv.nd] = False
        f, g = np.flatnonzero(inner), np.flatnonzero(~inner)
        sol = lift.copy()
        for k in range(nt // 2 + 1):
            dt = 1 - np.exp(-2j * np.pi * k / nt)
            C = sp.bmat([[None, -sp.kron(Iu, dv), dt * sp.kron(Iu, Jv)],
                         [sp.kron(Ju, dv), None, -sp.kron(du, Jv)],
                         [-dt * sp.kron(Ju, Iv), sp.kron(du, Iv), None]]).tocsr()
            M = sp.bmat([[self.md[k] * self.M2[0][0], None, self.md[k] * self.M2[0][1]],
                         [None, self.mb[k] * self.Mt, None],
                         [self.md[k] * self.M2[1][0], None, self.md[k] * self.M2[1][1]]]).tocsr()
            K = (C.conj().T @ M @ C).tocsr()
            D = abs(K.diagonal()).max()
            lu = spla.splu((K[f][:, f] + 1e-10 * D * sp.identity(len(f))).tocsc())
            rhs = -(K[f][:, g] @ lift[:, k, g].T)
            x = lu.solve(rhs)
            x += lu.solve(rhs - K[f][:, f] @ x)        # refine away the shift
            sol[:, k, f] = x.T
            if 0 < k < nt - k:
                sol[:, nt - k] = sol[:, k].conj()
        a = np.fft.ifft(sol, axis=1).real
        q = np.cumsum([0, *sizes])
        return [[[a[2 * r + c][:, q[i]:q[i + 1]].reshape(nt, -1, [sv.n, sv.n, sv.nd][i]).transpose(1, 0, 2) for i in range(3)]
                 for c in range(2)] for r in range(3)]

    def curl(self, a):
        """2-form of a 1-form, by differences of coefficients."""
        (su, st, sv), (x, y, z) = self.s, a
        D = lambda s, c, ax: np.diff(c, axis=ax) if not s.periodic else c - np.roll(c, 1, ax)
        return [D(st, z, 1) - D(sv, y, 2), D(sv, x, 2) - D(su, z, 0), D(su, y, 0) - D(st, x, 1)]

    def equilibrium_form(self):
        """grad psi x grad phi + F grad phi as a 2-form, divergence-free exactly."""
        su, st, sv = self.s
        nt = st.n
        a = [np.zeros((su.nd, nt, sv.n)), np.repeat(self.psi[:, None] * PERIOD / nt, nt, 1), np.zeros((su.n, nt, sv.nd))]
        b = self.curl(a)
        x, w = np.polynomial.legendre.leggauss(5)
        q = []
        for s in (su, sv):                             # toroidal flux through grid cells
            g = greville(s) if not s.periodic else s.breaks
            n = s.nd
            p = g[:-1, None] + np.diff(g)[:, None] * (x + 1) / 2
            ww = np.diff(g)[:, None] * w / 2
            q.append((p, ww, np.einsum("ij,ijk->ik", ww, s.D(p.ravel()).toarray().reshape(len(p), 5, n))))
        (pu, wu, Hu), (pv, wv, Hv) = q
        R, Z, Ru, Rv, Zu, Zv = self.section(pu.ravel(), pv.ravel())
        psi = su.B(pu.ravel()) @ self.psi @ sv.B(pv.ravel()).T
        f = (toroidal_F(psi) / R * (Ru * Zv - Rv * Zu)).reshape(len(pu), 5, len(pv), 5)
        e = np.einsum("ia,iajb,jb->ij", wu, f, wv)
        b[1] = b[1] + np.linalg.solve(Hu, np.linalg.solve(Hv, e.T).T)[:, None]
        return b

    def evaluate(self, b, u, t, v):
        """Cartesian B of a 2-form at scattered points."""
        su, st, sv = self.s
        ev = lambda c, k: np.einsum("qi,qj,qk,ijk->q", *[getattr(s, z)(x).toarray() for s, z, x in zip(self.s, k, (u, t, v))], c, optimize=True)
        w = [ev(c, k) for c, k in zip(b, ("BDD", "DBD", "DDB"))]
        R, Z, Ru, Rv, Zu, Zv = self.section.at(u, v)
        J, ph = PERIOD * R * (Ru * Zv - Rv * Zu), PERIOD * t
        BR, Bp, BZ = (w[0] * Ru + w[2] * Rv) / J, w[1] * PERIOD * R / J, (w[0] * Zu + w[2] * Zv) / J
        X = np.stack([R * np.cos(ph), R * np.sin(ph), Z], -1)
        return X, np.stack([BR * np.cos(ph) - Bp * np.sin(ph), BR * np.sin(ph) + Bp * np.cos(ph), BZ], -1)

    def table(self, b, steps):
        """Piecewise polynomials in (u, v) at the 2 steps stages of one period."""
        t = np.arange(2 * steps) / (2 * steps)
        out = []
        for c, k in zip(b, ("BDD", "DBD", "DDB")):
            T = getattr(self.s[1], k[1])(t).toarray()
            x = np.einsum("tk,ukv->tuv", T, c)
            y = np.einsum("aiu,tuv->taiv", cell_polys(self.s[0], k[0]), x, optimize=True)
            y = np.einsum("bjv,taiv->tabij", cell_polys(self.s[2], k[2]), y, optimize=True)
            full = np.zeros(y.shape[:3] + (4, 4))
            full[..., :y.shape[3], :y.shape[4]] = y
            out.append(full)
        return np.stack(out, 3)                        # (stage, cell u, cell v, component, 4, 4)


def combine(parts, current, phases=PHASES):
    """Sum of the rows for a peak current in ampere-turns."""
    w = [(np.cos(3 * np.radians(phases[r])), np.sin(3 * np.radians(phases[r]))) for r in ROWS]
    return [current * sum(w[r][c] * parts[r][c][i] for r in range(3) for c in range(2)) for i in range(3)]


@njit(cache=True)
def _slope(T, k, u, v):
    nu, nv = T.shape[1], T.shape[2]
    x, y = u * nu, (v % 1.0) * nv
    a, b = min(int(x), nu - 1), min(int(y), nv - 1)
    x, y = x - a, y - b
    r = np.zeros(3)
    for c in range(3):
        for i in range(3, -1, -1):
            s = 0.0
            for j in range(3, -1, -1):
                s = s * y + T[k, a, b, c, i, j]
            r[c] = r[c] * x + s
    return r[0] / r[1], r[2] / r[1]


@njit(parallel=True, cache=True)
def follow(Teq, Tc, amp, u0, v0, periods, sign, every):
    """RK4 along B (sign 1) or against it (-1). Returns positions every `every`
    steps, the number of steps each line lived before it met a boundary, and where
    it ended: u, v and the number of steps with its fraction."""
    T = Teq + amp * Tc
    n2 = T.shape[0]
    steps = n2 // 2
    total = periods * steps
    out = np.full((total // every + 1, 2, len(u0)), np.nan)
    life = np.full(len(u0), total)
    end = np.zeros((3, len(u0)))
    h = sign / steps
    for q in prange(len(u0)):
        u, v = u0[q], v0[q]
        out[0, 0, q], out[0, 1, q] = u, v
        for n in range(total):
            k = (2 * n * sign) % n2
            a = _slope(T, k, u, v)
            ua, va = u + h / 2 * a[0], v + h / 2 * a[1]
            if not 0 <= ua <= 1:
                life[q] = n; break
            b = _slope(T, (k + sign) % n2, ua, va)
            ub, vb = u + h / 2 * b[0], v + h / 2 * b[1]
            if not 0 <= ub <= 1:
                life[q] = n; break
            c = _slope(T, (k + sign) % n2, ub, vb)
            uc, vc = u + h * c[0], v + h * c[1]
            if not 0 <= uc <= 1:
                life[q] = n; break
            d = _slope(T, (k + 2 * sign) % n2, uc, vc)
            u, v = u + h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]), v + h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
            if not 0 <= u <= 1:
                life[q] = n; break
            if (n + 1) % every == 0:
                out[(n + 1) // every, 0, q], out[(n + 1) // every, 1, q] = u, v
        part = 0.0
        if life[q] < total:                     # exact place of the crossing
            a = _slope(T, (2 * life[q] * sign) % n2, u, v)
            if a[0] != 0:
                part = min(max(((1.0 if h * a[0] > 0 else 0.0) - u) / (h * a[0]), 0.0), 1.0)
            u, v = u + part * h * a[0], v + part * h * a[1]
        end[0, q], end[1, q], end[2, q] = u, v, life[q] + part
    return out, life, end


def start_points(model, level, v=0.0):
    """u on the ray v at which the normalised flux takes the given values."""
    from equilibrium import psi_norm
    g = np.linspace(0, 1, 4001)
    R, Z = model.section.at(g, v + 0 * g)[:2]
    return np.interp(level, psi_norm(R, Z), g)


def flux_of(model, u, v):
    from equilibrium import psi_norm
    R, Z = model.section.at(u, v)[:2]
    return psi_norm(R, Z)


def safety_profile(model, Teq, levels, turns=300):
    u = start_points(model, levels)
    o, _, _ = follow(Teq, 0 * Teq, 0.0, u, 0 * u, NFP * turns, 1, Teq.shape[0] // 2)
    return turns / abs(o[-1, 1] - o[0, 1])


def resonances(model, Teq, forms, n=3, angles=24):
    """Surfaces q = m/n and the resonant drive of each 1-form in the list.

    The field lines obey a Hamiltonian H = psi_p; a perturbation adds to it the
    mean of A.dl per radian along the closed unperturbed line. Displacing that
    line in phi gives the harmonic, as a complex amplitude.
    Returns rows (m, flux, gain) and the amplitudes, one column per form.
    """
    lv = np.r_[np.linspace(0.37, 0.95, 80), 1 - np.geomspace(0.049, 2e-3, 50)]
    q = safety_profile(model, Teq, lv)
    su, st, sv = model.s
    steps = Teq.shape[0] // 2
    tt = np.arange(steps) / steps
    TT = [getattr(st, k)(tt).toarray() for k in "BDB"]
    A = [[np.einsum("tk,ikj->tij", T, c) for c, T in zip(a, TT)] for a in forms]
    rows, amp = [], []
    for m in range(int(np.ceil(q[0] * n)), int(q[-1] * n) + 1):
        s = np.interp(m / n, q, lv)
        dq = np.gradient(q, lv)[np.argmin(abs(lv - s))] / (-LAMBDA * PSI_AXIS)
        u0 = np.atleast_1d(start_points(model, s))
        o, _, _ = follow(Teq, 0 * Teq, 0.0, u0, 0 * u0, m * NFP, 1, 1)
        N = m * NFP * steps
        uu, vv = o[:N, 0, 0], o[:N, 1, 0]
        sl = np.array([_slope(Teq, 2 * (i % steps), x, y) for i, (x, y) in enumerate(zip(uu, vv))])
        Bu, Du, Bv, Dv = su.B(uu).toarray(), su.D(uu).toarray(), sv.B(vv % 1).toarray(), sv.D(vv % 1).toarray()
        Du, Dv = Du * sl[:, :1], Dv * sl[:, 1:]
        z = np.zeros(len(forms), complex)
        for shift in np.arange(angles) * steps // angles:
            ti = (np.arange(N) + shift) % steps
            for c in range(steps):
                w = np.flatnonzero(ti == c)
                pair = lambda X, C, Y: np.sum((X[w] @ C) * Y[w])
                for j, a in enumerate(A):
                    val = pair(Du, a[0][c], Bv) + pair(Bu, a[1][c], Bv) + pair(Bu, a[2][c], Dv)
                    z[j] += val / (N * PERIOD) * np.exp(2j * np.pi * shift / steps) * 2 / angles
        rows.append((m, s, 2 * np.sqrt((m / n) / dq) / (-LAMBDA * PSI_AXIS)))
        amp.append(z)
    return np.array(rows), np.array(amp)


def islands(rows, amp, phases=PHASES):
    """m, position and half width in normalised flux for one ampere-turn; the
    width 2 sqrt(h q / q') grows with the square root of the current. amp comes
    from the six forms (row, cos or sin) of Model.coil_potentials."""
    w = np.array([f(3 * np.radians(phases[r])) for r in ROWS for f in (np.cos, np.sin)])
    return np.c_[rows[:, :2], rows[:, 2] * np.sqrt(abs(amp @ w))]


def overlap(isl, current):
    """Chirikov parameters of neighbours and the overlap width counted inwards
    from the separatrix, the quantity correlated with ELM suppression in DIII-D."""
    m, s, w = isl.T
    w = w * np.sqrt(current)
    sigma = (w[1:] + w[:-1]) / np.diff(s)
    inner = 1.0
    for i in range(len(sigma) - 1, -1, -1):
        if sigma[i] < 1:
            break
        inner = s[i] - w[i]
    return sigma, 1 - inner
