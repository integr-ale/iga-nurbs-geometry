"""Current scan for the ELM coils: figure edge.png and the data of the 3D page.

python edge.py [folder]   writes edge.png here, data.json in viewer/
"""
import base64
import json
import pathlib

import numpy as np

from elm_coils import (LAMBDA, NFP, PERIOD, PHASES, ROWS, Model, coil_path, combine, flux_of, follow, islands, overlap,
                       resonances, start_points)
from equilibrium import AXIS, XPOINT, radius

HERE = pathlib.Path(__file__).parent
STEPS, TURNS = 24, 300
LEVELS = np.linspace(0.60, 0.998, 80)


def losses(model, T, current, angles=12):
    """Share of the lines starting on each flux surface that reach the wall."""
    u = np.concatenate([start_points(model, LEVELS, k / angles) for k in range(angles)])
    v = np.repeat(np.arange(angles) / angles, len(LEVELS))
    _, life, _ = follow(*T, current, u, v, NFP * TURNS, 1, STEPS)
    return (life < NFP * TURNS * STEPS).reshape(angles, -1).mean(0)


def crossings(model, T, current, levels, turns):
    """Positions at phi = 0 and 270 degrees (and their images by 120 degrees)."""
    u = start_points(model, levels)
    o, life, _ = follow(*T, current, u, 0 * u, NFP * turns, 1, STEPS // 4)
    return [o[0::4], o[1::4]], life / (NFP * STEPS)


def landings(model, T, current, rng, n=9000):
    """(v, fraction of a period) where lines from inside the edge meet the wall."""
    u, v = rng.uniform(0.3, 1, 4 * n), rng.uniform(0, 1, 4 * n)
    s = flux_of(model, u, v)
    ok = np.flatnonzero((s > 0.75) & (s < 0.997) & (model.section.at(u, v)[1] > XPOINT[1]))[:n]
    out = []
    for sign in (1, -1):
        _, life, end = follow(*T, current, u[ok], v[ok], NFP * 150, sign, STEPS)
        hit = (life < NFP * 150 * STEPS) & (end[0] > 0.5)
        out.append(np.c_[end[1][hit] % 1, (sign * end[2][hit] / STEPS) % 1])
    return np.vstack(out)[:n]


def pack(x, kind=np.int16):
    return base64.b64encode(np.ascontiguousarray(x, kind).tobytes()).decode()


def export(model, T, table):
    """Everything the page draws, in millimetres and tenths of a degree."""
    rng = np.random.default_rng(3)
    at = lambda u, v: np.stack(model.section.at(u, v)[:2], -1)
    ring = lambda r, th: np.round(np.c_[AXIS[0] + r * np.cos(th), AXIS[1] + r * np.sin(th)], 3).tolist()
    th = np.linspace(0, 2 * np.pi, 121)[:-1]
    v = th / (2 * np.pi)
    w = {r: np.cos(3 * (np.radians(ROWS[r][0] + 40 * np.arange(9)) - np.radians(PHASES[r]))) for r in ROWS}
    head = {"core": ring(radius(0.6, th), th), "edge": ring(radius(0.9995, th), th), "wall": np.round(at(1 + 0 * v, v), 3).tolist(),
            "coils": [{"path": np.round(coil_path(r, j, 6)[:-1], 3).tolist(), "i": round(float(w[r][j]), 3)} for r in ROWS for j in range(9)]}
    rows = [head]
    for I in (0, 15, 30, 45, 60, 75, 90):
        lv = np.r_[np.linspace(0.605, 0.9, 50), np.linspace(0.9, 0.998, 50)]
        faces, life = crossings(model, T, I * 1e3, lv, 55)
        rec = {"kA": I, "faces": []}
        for o in faces:
            ok = np.isfinite(o[:, 0])
            p = at(o[:, 0], o[:, 1])[ok] * 1000
            col = np.broadcast_to(np.where(life < 55 * 0.999, np.minimum(life, 54), 255), ok.shape)[ok]
            rec["faces"].append({"p": pack(np.round(p)), "life": pack(np.round(col), np.uint8)})
        # a few lines in space, cut where they meet the wall
        lv = np.r_[0.90, 0.93, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.988, 0.99, 0.993, 0.996]
        va = np.arange(12) * 5 % 12 / 12
        ua = np.array([start_points(model, a, b) for a, b in zip(lv, va)])
        o, life, _ = follow(*T, I * 1e3, ua, va, NFP * 9, 1, 1)
        rec["lines"] = []
        for q in range(12):
            k = np.flatnonzero(np.isfinite(o[:, 0, q]))
            P = at(o[k, 0, q], o[k, 1, q])
            f = PERIOD * (k / STEPS + q % 3)
            X = np.c_[P[:, 0] * np.cos(f), P[:, 0] * np.sin(f), P[:, 1]]
            rec["lines"].append({"p": pack(np.round(X * 1000)), "lost": bool(life[q] < NFP * 9 * STEPS)})
        land = landings(model, T, I * 1e3, rng)
        P = at(1 + 0 * land[:, 0], land[:, 0])
        rec["strikes"] = {"p": pack(np.round(np.c_[P * 1000, land[:, 1] * 1200]))}
        lost = table[I]
        rec["profile"] = np.round(lost, 3).tolist()
        rec["deepest"] = round(float(LEVELS[np.flatnonzero(lost > 0)[0]]), 3) if lost.any() else None
        rows.append(rec)
        print(f"{I} kAt: {len(land)} strikes, deepest lost surface {rec['deepest']}")
    (HERE / "viewer").mkdir(exist_ok=True)
    (HERE / "viewer" / "data.json").write_text("[" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "]\n")


def figure(model, T, currents, lost, isl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ground, ink, pink, pale = "#1b0e17", "#f7e9ee", "#ff5c93", "#b9d3df"
    plt.rcParams.update({"font.size": 12, "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.edgecolor": "#8d6f7f", "axes.facecolor": ground, "figure.facecolor": ground})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.6), width_ratios=(1.5, 1), layout="constrained")
    lv = np.linspace(0.6, 0.999, 190)
    faces, life = crossings(model, T, 45e3, lv, 130)
    o = faces[0]
    s = flux_of(model, o[:, 0], o[:, 1])
    x = ((o[:, 1] + 0.5) % 1 - 0.5) * 360
    gone = life < 130 * 0.999
    a.plot(x[:, ~gone], s[:, ~gone], ".", ms=1.1, color=pale, mew=0)
    a.plot(x[:, gone], s[:, gone], ".", ms=1.5, color=pink, mew=0)
    a.set(xlim=(-180, 180), ylim=(0.6, 1.0), xticks=[-180, -90, 0, 90, 180], xlabel="Poloidal angle (degrees)",
          ylabel="Normalised flux (0 = centre, 1 = edge)")
    a.set_title("Field-line crossings at 45 kAt: pink lines reach the wall", loc="left", fontsize=13)
    for m, p, _ in isl:
        if p > 0.62 and p < 0.99:
            a.annotate(f"q = {m:.0f}/3", (182, p), xycoords="data", va="center", fontsize=11, annotation_clip=False)
    cm = LinearSegmentedColormap.from_list("x", [ground, "#7d2a52", pink, "#fff1e6"])
    im = b.pcolormesh(currents, LEVELS, lost.T * 100, cmap=cm, vmin=0, vmax=100, shading="nearest", rasterized=True)
    fig.colorbar(im, ax=b, label=f"Lines lost within {TURNS} turns (%)", shrink=0.8).outline.set_visible(False)
    b.set(ylim=(0.6, 1.0), xlabel="Peak coil current (kAt)")
    b.set_title("The leaking layer grows with current", loc="left", fontsize=13)
    for z in (a, b):
        z.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "edge.png", dpi=150)


def main():
    model = Model(12, 96, 96)
    parts = model.coil_potentials()
    Teq = model.table(model.equilibrium_form(), STEPS)
    T = Teq, model.table(model.curl(combine(parts, 1.0)), STEPS)
    isl = islands(*resonances(model, Teq, [c for r in parts for c in r]))
    currents = np.arange(0, 91, 3)
    table = {int(I): losses(model, T, I * 1e3) for I in currents}
    for I in currents[::5]:
        sigma, width = overlap(isl, max(I, 1) * 1e3)
        print(f"{I} kAt: overlap of neighbouring islands {np.round(sigma, 2)}, overlap width {width:.3f}, lines lost {table[int(I)].mean():.1%}")
    figure(model, T, currents, np.array(list(table.values())), isl)
    export(model, T, table)


if __name__ == "__main__":
    main()
