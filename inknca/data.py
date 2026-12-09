"""Target images and the ink deposits training starts from."""
import math

import numpy as np
import torch
from numpy.fft import irfft2, rfft2
from PIL import Image, ImageDraw


def load_target(path, size=32):
    """An image as ink density in [0, 1] (dark = ink; transparent = paper), cropped to its ink and fitted
    into a size x size canvas with a 1-site margin. A light drawing on a dark background is inverted.
    The ink budget is the image's sum."""
    im = Image.open(path)
    alpha = np.asarray(im.convert("RGBA"), dtype=np.float32)[..., 3] / 255.0
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
    border_a = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    light_on_dark = (border * border_a).mean() < 0.5 and border_a.mean() > 0.5
    a = (g if light_on_dark else 1.0 - g) * alpha
    a = np.where(a < 0.02, 0.0, a)
    ys, xs = np.nonzero(a)
    if len(ys) == 0:
        raise ValueError(f"{path} has no ink")
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = (size - 2) / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = Image.fromarray((a * 65535).astype(np.uint16)).convert("F").resize((nw, nh), Image.LANCZOS)
    out = np.zeros((size, size), np.float32)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = np.clip(np.asarray(small, dtype=np.float32) / 65535.0, 0, 1)
    return out


def center_of_mass(x):
    """(cy, cx) of an (H, W) array or tensor."""
    x = torch.as_tensor(x, dtype=torch.float64)
    m = x.sum()
    return (float((x.sum(1) * torch.arange(x.shape[0], dtype=torch.float64)).sum() / m),
            float((x.sum(0) * torch.arange(x.shape[1], dtype=torch.float64)).sum() / m))


def place_target(target, H, W, cy, cx):
    """The target on an H x W canvas with its centre of mass at (cy, cx). Raises ValueError if it doesn't fit."""
    t = torch.as_tensor(target, dtype=torch.float32)
    th, tw = t.shape
    tcy, tcx = center_of_mass(t)
    oy, ox = int(round(cy - tcy)), int(round(cx - tcx))
    if oy < 0 or ox < 0 or oy + th > H or ox + tw > W:
        raise ValueError(f"target does not fit at ({cy:.1f}, {cx:.1f}) in {H}x{W}")
    out = torch.zeros(H, W)
    out[oy:oy + th, ox:ox + tw] = t
    return out


def placement_range(target, H, W, margin=2):
    """Where the target's centre of mass can go: (y_lo, y_hi, x_lo, x_hi)."""
    th, tw = target.shape
    tcy, tcx = center_of_mass(target)
    return tcy + margin, H - th + tcy - margin, tcx + margin, W - tw + tcx - margin


# ---------------------------------------------------------------- deposits
# Each returns an (H, W) array centred near (cy, cx) and holding exactly `budget` ink.

def _gauss(H, W, cy, cx, s):
    return np.exp(-((np.arange(H)[:, None] - cy) ** 2 + (np.arange(W)[None, :] - cx) ** 2) / (2 * s * s))


def blob(H, W, cy, cx, rng, budget):
    """A few overlapping Gaussians."""
    g = np.zeros((H, W))
    for _ in range(rng.integers(1, 5)):
        oy, ox = rng.normal(0, 1.5, 2)
        g += rng.uniform(0.5, 1.0) * _gauss(H, W, cy + oy, cx + ox, rng.uniform(1.0, 2.5))
    g[g < 1e-3 * g.max()] = 0
    return g * (budget / g.sum())


def scribble(H, W, cy, cx, rng, budget, n=None):
    """A short random walk drawn with a thick pen."""
    n = n or int(rng.integers(8, 24))
    pts = [np.zeros(2)]
    ang = rng.uniform(0, 2 * math.pi)
    for _ in range(n):
        ang += rng.normal(0, 0.8)
        pts.append(pts[-1] + 0.8 * np.array([math.sin(ang), math.cos(ang)]))
    pts = np.array(pts) - np.mean(pts, 0)
    g = np.zeros((H, W))
    s = rng.uniform(0.7, 1.2)
    for py, px in pts:
        g = np.maximum(g, _gauss(H, W, cy + py, cx + px, s))
    g[g < 1e-3] = 0
    return g * (budget / g.sum())


stroke_max = 36.0  # longest stroke; training raises it as the curriculum goes on


def stroke(H, W, cy, cx, rng, budget, thin=False):
    """A long, gently curving pen stroke with varying pressure."""
    n = int(rng.uniform(10, stroke_max) / 0.5)
    ang = rng.uniform(0, 2 * math.pi)
    turn = rng.normal(0, 0.03)
    pts = [np.zeros(2)]
    for _ in range(n):
        ang += turn + rng.normal(0, 0.05)
        pts.append(pts[-1] + 0.5 * np.array([math.sin(ang), math.cos(ang)]))
    pts = np.array(pts) - np.mean(pts, 0)
    pressure = 0.6 + 0.4 * np.abs(np.sin(np.linspace(0, rng.uniform(1, 4), len(pts)) + rng.uniform(0, 3)))
    g = np.zeros((H, W))
    s = rng.uniform(0.6, 1.1) if thin else rng.uniform(0.8, 2.0)
    for (py, px), w in zip(pts, pressure):
        g = np.maximum(g, w * _gauss(H, W, cy + py, cx + px, s))
    g[g < 1e-3] = 0
    return g * (budget / g.sum())


def pen(H, W, cy, cx, rng, budget):
    """A thin pen line, like drawing in the demo."""
    return stroke(H, W, cy, cx, rng, budget, thin=True)


def big_scribble(H, W, cy, cx, rng, budget):
    return scribble(H, W, cy, cx, rng, budget, n=int(rng.integers(24, 64)))


def ellipse(H, W, cy, cx, rng, budget):
    """An elongated Gaussian at a random angle."""
    a = rng.uniform(1.0, 3.0)
    b = a * rng.uniform(1.0, 6.0)
    th = rng.uniform(0, math.pi)
    ys, xs = np.arange(H)[:, None] - cy, np.arange(W)[None, :] - cx
    u = xs * math.cos(th) + ys * math.sin(th)
    v = -xs * math.sin(th) + ys * math.cos(th)
    g = np.exp(-(u / b) ** 2 / 2 - (v / a) ** 2 / 2)
    g[g < 1e-3] = 0
    return g * (budget / g.sum())


def polygon(H, W, cy, cx, rng, budget):
    """A filled star-shaped polygon, sometimes denser towards one side."""
    n = int(rng.integers(3, 10))
    angs = np.sort(rng.uniform(0, 2 * math.pi, n))
    rad = rng.uniform(3, 10) * rng.uniform(0.5, 1.0, n)
    im = Image.new("L", (W * 4, H * 4), 0)
    ImageDraw.Draw(im).polygon([((cx + r * math.cos(a)) * 4, (cy + r * math.sin(a)) * 4)
                                for a, r in zip(angs, rad)], fill=255)
    g = np.asarray(im.resize((W, H), Image.BOX), dtype=np.float64) / 255
    if rng.random() < 0.5:
        d = rng.normal(size=2)
        g = g * np.clip(1 + 0.08 * (d[0] * (np.arange(H)[:, None] - cy) + d[1] * (np.arange(W)[None, :] - cx)), 0.2, 2)
    if g.sum() == 0:
        return blob(H, W, cy, cx, rng, budget)
    return g * (budget / g.sum())


def clump(H, W, cy, cx, rng, budget):
    """A lumpy patch: smoothed noise inside a soft disc."""
    r = rng.uniform(3, 9)
    noise = rng.random((H, W))
    k = _gauss(9, 9, 4, 4, rng.uniform(0.6, 1.5))
    sm = np.roll(irfft2(rfft2(noise) * rfft2(np.pad(k, ((0, H - 9), (0, W - 9)))), s=(H, W)), (-4, -4), (0, 1))
    sm = np.clip(sm - np.quantile(sm, rng.uniform(0.3, 0.7)), 0, None)
    g = sm * _gauss(H, W, cy, cx, r)
    g[g < 1e-3 * g.max()] = 0
    return g * (budget / g.sum())


def cloud(H, W, cy, cx, rng, budget):
    """The budget spread thin and wide."""
    g = _gauss(H, W, cy, cx, rng.uniform(4, 9))
    if rng.random() < 0.5:
        g = g * (0.5 + rng.random((H, W)))
    g[g < 1e-2] = 0
    return g * (budget / g.sum())


# The order matters: a deposit kind is drawn by its index.
KINDS = {"blob": blob, "scribble": scribble, "stroke": stroke, "big_scribble": big_scribble, "ellipse": ellipse,
         "polygon": polygon, "clump": clump, "cloud": cloud, "pen": pen}


def random_deposit(H, W, rng, budget, cy, cx):
    name = list(KINDS)[rng.integers(len(KINDS))]
    return torch.as_tensor(KINDS[name](H, W, cy, cx, rng, budget), dtype=torch.float32)


def split_deposit(H, W, rng, budget, cy, cx, spread=22, max_apart=None, kinds=KINDS):
    """The budget split unevenly over 2-3 deposits (each one of `kinds`) whose combined centre of mass
    is (cy, cx), no two of them more than `max_apart` apart."""
    n = int(rng.integers(2, 4))
    frac = np.maximum(rng.dirichlet(np.ones(n)), 0.05)
    frac /= frac.sum()
    for _ in range(100):
        offs = rng.uniform(-1, 1, (n, 2)) * spread
        if max_apart is None or max(np.hypot(*(offs[i] - offs[j])) for i in range(n) for j in range(i + 1, n)) <= max_apart:
            break
    offs -= (frac[:, None] * offs).sum(0)
    g = np.zeros((H, W))
    for f, (oy, ox) in zip(frac, offs):
        name = list(kinds)[rng.integers(len(kinds))]
        g += kinds[name](H, W, min(max(cy + oy, 4), H - 5), min(max(cx + ox, 4), W - 5), rng, budget * f)
    return torch.as_tensor(g * (budget / g.sum()), dtype=torch.float32)
