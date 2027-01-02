"""One regime of edge turbulence: python regimes.py quiet|turbulent|hot|coils|control folder [start.npz]

Writes folder/<name>.npz (snapshots every 0.125 time units, flux history and mean
density), and folder/<name>_last.npz to start another run from. Needs fields.npz
in the folder: the tables of the equilibrium and coil fields (made if missing).
"""
import pathlib
import sys
import time

import numpy as np

from elm_coils import Model, combine
from plasma import Plasma

COMMON = dict(nu=32, nv=192, planes=12, dt=0.0125, rho=0.05, D=3e-3, visc=4e-3)
# inner: density at the inner boundary; sigma: parallel conductivity, which rises
# with temperature; kA: coil current; settle, record: time units
REGIMES = {
    "quiet": dict(inner=0.6, sigma=20.0, chi=5.0, settle=0, record=12),
    "turbulent": dict(inner=3.0, sigma=20.0, chi=5.0, settle=12, record=12),
    "hot": dict(inner=3.0, sigma=150.0, chi=5.0, settle=18, record=12),
    "coils": dict(inner=3.0, sigma=150.0, chi=5.0, kA=90.0, settle=12, record=12),
    "control": dict(inner=3.0, sigma=150.0, chi=5.0, settle=12, record=12)}   # the same with the coils off


def fields(folder):
    f = folder / "fields.npz"
    if not f.exists():
        m = Model(12, 96, 96)
        np.savez(f, eq=m.table(m.equilibrium_form(), 24), coil=m.table(m.curl(combine(m.coil_potentials(), 1.0)), 24))
    z = np.load(f)
    return z["eq"], z["coil"]


def main(name, folder, start=None):
    folder = pathlib.Path(folder)
    eq, coil = fields(folder)
    o = dict(REGIMES[name])
    kA, settle, record = o.pop("kA", 0.0), o.pop("settle"), o.pop("record")
    p = Plasma(eq, **COMMON, **o)
    p.start(noise=0.3)
    if kA:
        p.coils(eq + kA * 1e3 * coil)
    if start:
        z = np.load(start)
        p.n, p.phi = z["n"] * p.inner / z["n"][0, 0, 0], z["phi"]
    n, phi, stats, mean, t0 = [], [], [], 0, time.time()
    if not settle:
        n.append(p.n.astype("f4")), phi.append(p.phi.astype("f4"))
    for i in range(1, round((settle + record) / p.dt) + 1):
        p.step()
        if i % 10:
            continue
        zonal = p.phi.mean((0, 2))
        stats.append((p.t, p.flux()[16], np.ptp(zonal), np.sqrt(((p.n - p.n.mean(0))**2).mean()), np.sqrt(((p.phi - p.phi.mean(0))**2).mean())))
        if not np.isfinite(stats[-1]).all():
            sys.exit(f"{name}: blew up at t = {p.t}")
        if p.t > settle + 1e-9:
            n.append(p.n.astype("f4")), phi.append(p.phi.astype("f4"))
            mean = mean + p.n.mean(0)
        if i % 80 == 0:
            print(name, *np.round(stats[-1], 4), f"{(time.time() - t0) / i:.2f} s", flush=True)
            np.savez(folder / f"{name}_last.npz", n=p.n, phi=p.phi)
    np.savez(folder / f"{name}.npz", n=np.array(n), phi=np.array(phi), stats=np.array(stats), mean=mean / len(n), inner=p.inner)
    print(name, "done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
