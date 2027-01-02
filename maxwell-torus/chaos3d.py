"""The whole torus in 3D: a thin bundle of field lines, symmetric wall against
rippled wall. Writes chaos3d.gif and chaos3d.png.

Colour is the magnetic surface of the symmetric field at the same relative depth
in the gap, so without ripple a bundle keeps its colour for ever. A wedge is cut away; on its
face every past crossing is kept, which is the 2D section of chaos.py.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import LinearNDInterpolator
import matplotlib
matplotlib.use("Agg")
from matplotlib import colormaps, font_manager

from chaos import INNER, OUTER, Lines, solve

W, H, SCALE = 1280, 920, 68.0                  # pixels; pixels per metre
CUT = np.radians(90)                          # wedge removed: phi in (-CUT, 0)
AZ, EL = np.radians(-40), np.radians(36)
M, N = 3, 1
VIEW = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
RIGHT = np.array([-np.sin(AZ), np.cos(AZ), 0])
UP = np.cross(VIEW, RIGHT)


def section(u, v, phi, eps):
    k = (1 + eps * np.cos(2 * np.pi * M * v - N * phi)) * u
    a = INNER(v % 1)
    return a + k[..., None] * (OUTER(v % 1) - a)


def embed(P, phi):
    return np.stack([P[..., 0] * np.cos(phi), P[..., 0] * np.sin(phi), P[..., 1]], -1)


class Canvas:
    def __init__(self):
        self.z, self.rgb = np.full(W * H, -np.inf), np.ones((W * H, 3))

    def splat(self, X, colour, size=0, bias=0.0):
        """Draws points nearest first wins; size is a half width in pixels."""
        X, colour = X.reshape(-1, 3), np.broadcast_to(colour, X.shape).reshape(-1, 3)
        x, y, z = W / 2 + SCALE * X @ RIGHT, H / 2 + 22 - SCALE * X @ UP, X @ VIEW + bias
        for i in range(-size, size + 1):
            for j in range(-size, size + 1):
                if i * i + j * j > size * size + 1:
                    continue
                a, b = np.round(x).astype(int) + i, np.round(y).astype(int) + j
                ok = (a >= 0) & (a < W) & (b >= 0) & (b < H)
                p, zz, cc = (b * W + a)[ok], z[ok], colour[ok]
                o = np.argsort(zz)
                p, zz, cc = p[o], zz[o], cc[o]
                win = zz > self.z[p]
                self.z[p[win]], self.rgb[p[win]] = zz[win], cc[win]


def scenery(eps):
    c = Canvas()
    phi, v = np.meshgrid(np.linspace(0, 2 * np.pi - CUT, 2600), np.linspace(0, 1, 1500, endpoint=False))
    T = INNER.derivative()(v)
    n = np.stack([T[..., 1] * np.cos(phi), T[..., 1] * np.sin(phi), -T[..., 0]], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = 0.60 + 0.34 * np.clip(n @ (VIEW * 0.6 + np.array([0, 0, 0.8])), 0, 1)
    c.splat(embed(INNER(v), phi), (light[..., None] * [0.90, 0.93, 0.97]))
    v = np.linspace(0, 1, 2400, endpoint=False)
    centre = np.array([6.0, 0.0])
    for f in (0.0, 2 * np.pi - CUT):
        for s in np.linspace(0, 1, 420):       # plasma, cut open
            c.splat(embed(centre + s * (INNER(v) - centre), f), [0.97, 0.90, 0.84])
        for s in np.linspace(0, 1, 90):
            c.splat(embed(section(s + 0 * v, v, f, eps), f), [0.93, 0.93, 0.93])
        c.splat(embed(section(1 + 0 * v, v, f, eps), f), [0.2, 0.2, 0.2], 1, 0.02)
        c.splat(embed(INNER(v), f), [0.45, 0.45, 0.45], 0, 0.02)
    return c


def trace(L, u, v, turns):
    """Like Lines.run, but keeps every fourth step: 16 positions per turn."""
    q, out, steps = 16, [(u, v)], L.steps
    H_ = 1 / steps
    for k in range(turns * steps):
        j = k % steps
        a = L.slope(2 * j, u, v)
        b = L.slope(2 * j + 1, u + H_ / 2 * a[0], v + H_ / 2 * a[1])
        d = L.slope(2 * j + 1, u + H_ / 2 * b[0], v + H_ / 2 * b[1])
        e = L.slope(2 * j + 2, u + H_ * d[0], v + H_ * d[1])
        u, v = u + H_ / 6 * (a[0] + 2 * b[0] + 2 * d[0] + e[0]), v + H_ / 6 * (a[1] + 2 * b[1] + 2 * d[1] + e[1])
        if (k + 1) % (steps // q) == 0:
            out.append((u, v))
    return np.array(out)


def main(frames=96, turns=200, bundle=500, eps=0.15):
    from geometry import nurbs_circle
    t = np.arange(16) / 16
    angle = np.unwrap(np.arctan2(*nurbs_circle(t)[0][::-1]))
    c0, b0, _ = solve(0.0)
    c1, b1, _ = solve(eps)

    # how strong is the ripple? same points of the plasma surface, both fields
    t_, v_ = np.linspace(0, 1, 48, endpoint=False), np.linspace(0, 1, 96, endpoint=False)
    def cart(c, b):
        pts = [np.array([0.0]), t_, v_]
        _, DF = c.geometry(*pts)
        bs = c.basis(2, pts)
        x = np.stack([m @ y for m, y in zip(bs, np.split(b, np.cumsum([m.shape[1] for m in bs])[:-1]))], -1)
        return np.einsum("...ij,...j->...i", DF, x.reshape(DF.shape[:-1])) / np.linalg.det(DF)[..., None]
    B, dB = cart(c0, b0), cart(c1, b1) - cart(c0, b0)
    rel = np.linalg.norm(dB, axis=-1) / np.linalg.norm(B, axis=-1)
    print(f"change of B on the plasma surface: rms {np.sqrt((rel**2).mean()):.2e}, max {rel.max():.2e}")

    L0, L1 = Lines(c0, b0), Lines(c1, b1)
    s = np.linspace(0, 1, 80)                  # surface label: depth at the outer midplane
    o = L0.run(s, 0 * s, 300)
    vv, uu, ss = (o[:, 1] % 1).ravel(), o[:, 0].ravel(), np.tile(s, 301)
    label = LinearNDInterpolator(np.c_[np.r_[vv - 1, vv, vv + 1], np.tile(uu, 3)], np.tile(ss, 3))
    rng = np.random.default_rng(0)
    u, v = 0.45 + 0.01 * rng.uniform(-1, 1, bundle), 0.01 * rng.uniform(-1, 1, bundle)
    cmap = colormaps["turbo"]
    data = []
    for L, e in ((L0, 0.0), (L1, eps)):
        o = trace(L, u, v, turns + 1)          # (step, 2, line)
        ph = angle[np.arange(len(o)) % 16][:, None]
        lab = label(o[:, 1] % 1, np.clip(o[:, 0], 1e-3, 1 - 1e-3))
        lab = np.where(np.isnan(lab), o[:, 0], lab)
        print(f"ripple {e:.0%}: surfaces reached by the bundle {np.percentile(lab[-16:], [1, 99]).round(3)}")
        data.append((o, lab, embed(section(o[:, 0], o[:, 1], ph, e), ph), cmap(0.06 + 0.88 * lab)[..., :3], e))
    base = [scenery(0.0), scenery(eps)]
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 30)
    frac = rng.uniform(0, 1, bundle)           # spreads the dots between the 16 planes
    images = []
    for j in range(frames):
        tau = turns * min(1, j / (frames - 14))**2
        k0 = int(round(tau * 16))
        page = Image.new("RGB", (W, 2 * H + 90), "white")
        for i, (b, (o, lab, X, col, e)) in enumerate(zip(base, data)):
            c = Canvas()
            c.z, c.rgb = b.z.copy(), b.rgb.copy()
            for first in (0, 12):               # the two faces of the wedge
                past = np.arange(first, k0 + 1, 16)
                c.splat(X[past], col[past], 1, 0.05)
            now = k0 + np.arange(16)            # one turn of the bundle
            mid = lambda a: a[now] + frac * (a[now + 1] - a[now])
            x, y = nurbs_circle((((now % 16)[:, None] + frac) / 16).ravel())[0].reshape(2, 16, -1)
            ph = np.arctan2(y, x) % (2 * np.pi)
            P = embed(section(mid(o[:, 0]), mid(o[:, 1]), ph, e), ph)
            seen = ph < 2 * np.pi - CUT
            c.splat(P[seen], cmap(0.06 + 0.88 * mid(lab))[..., :3][seen], 2, 0.03)
            page.paste(Image.fromarray((c.rgb.reshape(H, W, 3) * 255).astype(np.uint8)), (0, i * H + 20))
        d = ImageDraw.Draw(page)
        d.text((30, 14), "Symmetric wall", fill="black", font=font)
        d.text((30, H + 14), f"Wall with a {eps:.0%} helical ripple", fill="black", font=font)
        d.text((W - 30, 14), f"{tau:.0f} turns", fill="#555555", font=font, anchor="ra")
        y = 2 * H + 30
        bar = (cmap(0.06 + 0.88 * np.linspace(0, 1, 500))[None, :, :3] * 255).astype(np.uint8).repeat(26, 0)
        page.paste(Image.fromarray(bar), (W // 2 - 250, y))
        d.text((W // 2 - 265, y - 4), "plasma", fill="black", font=font, anchor="ra")
        d.text((W // 2 + 265, y - 4), "wall", fill="black", font=font)
        images.append(page.resize((W // 2, H + 45), Image.LANCZOS))
    page.save("chaos3d.png")
    swatch = images[-1].copy()                 # so that every colour of the bar gets a place
    swatch.paste(Image.fromarray(bar).resize((W // 2, H // 2)), (0, 0))
    pal = swatch.quantize(200)
    images = [m.quantize(palette=pal, dither=Image.Dither.NONE) for m in images]
    images[0].save("chaos3d.gif", save_all=True, append_images=images[1:], duration=85, loop=0)


if __name__ == "__main__":
    main()
