"""Packs the runs of regimes.py for the 3D page: python plasma_export.py folder name ..."""
import base64
import io
import json
import pathlib
import sys

import numpy as np
from numba import njit, prange
from PIL import Image

from derham import Splines
from elm_coils import NFP, PERIOD, _slope
from equilibrium import AXIS, R0, Annulus
from plasma import CS
from regimes import COMMON, REGIMES, fields
from elm_coils import flux_of

HERE = pathlib.Path(__file__).parent
NU, NV, NT = 64, 256, 49                           # samples across, round, and along one period
COLS, UP = 8, 48


@njit(cache=True)
def _b2(x):
    return 0.5 * (1 - x)**2, 0.5 + x * (1 - x), 0.5 * x * x


@njit(parallel=True, cache=True)
def advance(T, F0, F1, X, vel, c, geo, substeps, dt):
    """Ions stream along B at their own speed and drift with E x B. X holds
    (u, v, toroidal angle in periods); F0, F1 the potential's gradient at both ends."""
    nT, nu, nv = F0.shape[1:]
    lost = np.zeros(X.shape[1], np.bool_)
    for q in prange(X.shape[1]):
        u, v, t = X[0, q], X[1, q], X[2, q]
        for s in range(substeps):
            g = (s + 0.5) / substeps
            k = int(round((t % 1) * nT)) % nT
            x, y = u * (nu - 1), (v % 1) * nv
            i, j = min(int(x), nu - 2), int(y) % nv
            x, y, j1 = x - i, y - int(y), (j + 1) % nv
            bil = lambda A: (A[i, j] * (1 - y) + A[i, j1] * y) * (1 - x) + (A[i + 1, j] * (1 - y) + A[i + 1, j1] * y) * x
            du = (1 - g) * bil(F0[0, k]) + g * bil(F1[0, k])
            dv = (1 - g) * bil(F0[1, k]) + g * bil(F1[1, k])
            R = bil(geo)
            a = _slope(T, int((t % 1) * T.shape[0]) % T.shape[0], u, v)
            dphi = vel[q] * dt / substeps / (R * PERIOD)
            u += a[0] * dphi + c * du * dt / substeps
            v += a[1] * dphi + c * dv * dt / substeps
            t += dphi
            if not 0.0 < u < 1.0:
                lost[q] = True
                break
        X[0, q], X[1, q], X[2, q] = u, v, t
    return lost


def upsample(a):
    """Exact trigonometric interpolation along the torus, 12 planes to 48."""
    P = a.shape[0]
    f = np.fft.rfft(a, axis=0)
    f[-1] *= 0.5
    return np.fft.irfft(f, UP, axis=0) * UP / P


def tracers(run, T, rng, count=1400):
    sec = Annulus()
    su, sv = Splines(2, np.linspace(0, 1, COMMON["nu"] + 1)), Splines(2, np.linspace(0, 1, COMMON["nv"] + 1), True)
    u, v = np.linspace(0, 1, 97), np.arange(384) / 384
    R, Z, Ru, Rv, Zu, Zv = sec(u, v)
    J = Ru * Zv - Rv * Zu
    Bu, Bv, Gu, Gv = su.B(u), sv.B(v), su.D(u) @ su.d, sv.D(v) @ sv.d

    def drift(phi):
        p = upsample(phi.astype(float))
        return np.array([[-(Bu @ x @ Gv.T) / J for x in p], [(Gu @ x @ Bv.T) / J for x in p]])
    mean = Bu @ run["mean"] @ Bv.T * J * R             # start where the plasma is
    w = np.clip(mean, 0, None).ravel()
    pick = lambda m: rng.choice(w.size, m, p=w / w.sum())
    k = pick(count)
    X = np.array([u[k // 384] * 0.98 + 0.01, v[k % 384] + rng.uniform(0, 1 / 384, count), rng.uniform(0, NFP, count)])
    vel = rng.normal(0, CS, count)
    out, gone = [X.copy()], 0
    F0 = drift(run["phi"][0])
    for f in run["phi"][1:]:
        F1 = drift(f)
        lost = advance(T, F0, F1, X, vel, COMMON["rho"] * CS, R, 10, 0.125)
        gone += (lost & (X[0] >= 1)).sum()
        m = lost.sum()
        if m:                                            # replaced by new ions from the core side
            X[:, lost] = np.array([rng.uniform(0.01, 0.15, m), rng.uniform(0, 1, m), rng.uniform(0, NFP, m)])
            vel[lost] = rng.normal(0, CS, m)
        Y = X.copy()
        Y[0, lost] = -1                                  # the viewer hides the jump
        out.append(Y)
        F0 = F1
    o = np.array(out)
    o[:, 0] = np.where(o[:, 0] < 0, 65535, np.clip(o[:, 0], 0, 1) * 65000)
    o[:, 1], o[:, 2] = (o[:, 1] % 1) * 65535, (o[:, 2] % NFP) / NFP * 65535
    return np.round(o.transpose(0, 2, 1)).astype(np.uint16), gone


def main(folder, *names):
    folder = pathlib.Path(folder)
    eq, coil = fields(folder)
    sec = Annulus()
    u, v = np.linspace(0, 1, NU), np.linspace(0, 1, NV)
    # a flux surface, 90 % of the way out, as u(v)
    g = np.linspace(0, 1, 2001)
    from types import SimpleNamespace
    m = SimpleNamespace(section=sec)
    us = np.array([np.interp(0.9, flux_of(m, g, x + 0 * g), g) for x in v])
    a, b = (np.hypot(r[0][0] - AXIS[0], r[1][0] - AXIS[1]) for r in (sec(np.array([x]), v) for x in (0.0, 1.0)))
    head = {"axis": AXIS.round(4).tolist(), "inner": a.round(4).tolist(), "outer": b.round(4).tolist(), "surface": us.round(4).tolist()}
    (HERE / "plasma-viewer" / "shape.json").write_text(json.dumps(head) + "\n")
    su, sv = Splines(2, np.linspace(0, 1, COMMON["nu"] + 1)), Splines(2, np.linspace(0, 1, COMMON["nv"] + 1), True)
    Bu, Bv, Bs = su.B(u), sv.B(v % 1), su.B(us).toarray()
    bv = Bv.toarray()
    for name in names:
        r = np.load(folder / f"{name}.npz")
        n, top = r["n"], float(r["inner"])
        H = 2 * NU + NT
        tiles = len(n) + 1
        sheet = np.zeros((H * -(-tiles // COLS), NV * COLS), np.uint8)
        enc = lambda x: np.clip(np.round(x / (1.15 * top) * 255), 0, 255)
        full = np.array([np.einsum("vi,pij,vj->pv", Bs, upsample(x.astype(float)), bv, optimize=True) for x in n])
        ms = full.mean((0, 1))
        put = lambda k, x: sheet.__setitem__((slice((k // COLS) * H, (k // COLS + 1) * H), slice((k % COLS) * NV, (k % COLS + 1) * NV)), x)
        for k, x in enumerate(n):
            wave = np.vstack([full[k], full[k][:1]]) - ms
            put(k, np.vstack([enc(Bu @ x[0] @ Bv.T), enc(Bu @ x[3] @ Bv.T), np.clip(np.round(128 + wave / (0.3 * top) * 127), 0, 255)]))
        mean = enc(Bu @ r["mean"] @ Bv.T)
        put(len(n), np.vstack([mean, mean, np.full((NT, NV), 128)]))
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, "WEBP", quality=88, method=6)
        T = eq + REGIMES[name].get("kA", 0) * 1e3 * coil
        ions, gone = tracers(r, T, np.random.default_rng(5))
        s = r["stats"][-(len(n) - 1):]
        rec = {"name": name, "frames": len(n), "ions": ions.shape[1], "gone": int(gone), "flux": (s[:, 1]).round(4).tolist(),
               "zonal": s[:, 2].round(3).tolist(), "sheet": "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode(),
               "tracks": base64.b64encode(ions.tobytes()).decode()}
        f = HERE / "plasma-viewer" / f"{name}.json"
        f.write_text(json.dumps(rec) + "\n")
        print(name, f"sheet {len(buf.getvalue()) / 1e6:.2f} MB, file {f.stat().st_size / 1e6:.2f} MB, ions lost {gone}, flux {s[:, 1].mean():.3f}, zonal {s[:, 2].mean():.2f}")
    done = {f.stem: json.loads(f.read_text())["flux"] for f in (HERE / "plasma-viewer").glob("*.json") if f.stem in REGIMES}
    (HERE / "plasma-viewer" / "flux.json").write_text(json.dumps(done) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
