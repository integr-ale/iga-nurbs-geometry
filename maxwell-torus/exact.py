"""Exact modes of a torus with rectangular section: the cavity between two
coaxial cylinders of radii R1 < R2, closed by two plates at distance h."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, jvp, yv, yvp


def roots(f, top, n=4000):
    x = np.linspace(1e-3, top, n)
    y = f(x)
    return [brentq(f, a, b) for a, b, fa, fb in zip(x, x[1:], y, y[1:]) if fa * fb < 0]


def coaxial_spectrum(R1, R2, h, kmax2):
    """Sorted list of (k^2, name) up to kmax2, each repeated by multiplicity."""
    out, top = [], np.sqrt(kmax2) + 1e-9

    def add(a, ps, name, m):
        for p in ps:
            k2 = a * a + (p * np.pi / h)**2
            if k2 <= kmax2:
                out.extend([(k2, f"{name}{m}{p}")] * (2 if m else 1))
    P = int(top * h / np.pi) + 1
    add(0, range(1, P + 1), "TEM", 0)
    for m in range(int(top * R2) + 2):
        tm = lambda x: jv(m, x * R1) * yv(m, x * R2) - jv(m, x * R2) * yv(m, x * R1)
        te = lambda x: jvp(m, x * R1) * yvp(m, x * R2) - jvp(m, x * R2) * yvp(m, x * R1)
        for a in roots(tm, top):
            add(a, range(0, P + 1), "TM", m)
        for a in roots(te, top):
            add(a, range(1, P + 1), "TE", m)
    return sorted(out)
