"""Disturbances: ways of moving ink around without adding or removing any.

Each takes ink (H, W) and, where it says so, memory (C, H, W), and returns new copies. `memory` says what
happens to the memory: "move" carries it with the ink (an ink-weighted mix where ink lands on ink),
"keep" leaves it where it was, "zero" wipes it.
"""
import math

import torch
import torch.nn.functional as F

from .data import KINDS, center_of_mass


def _push(x, k):
    """Shift along the last axis by k sites; ink pushed past the edge piles up in the edge column."""
    if k == 0:
        return x
    out = torch.zeros_like(x)
    if k > 0:
        out[..., k:] = x[..., :-k]
        out[..., -1] += x[..., -k:].sum(-1)
    else:
        out[..., :k] = x[..., -k:]
        out[..., 0] += x[..., :-k].sum(-1)
    return out


def smudge(ink, rng):
    """Shift a band of rows or columns sideways, or drag a round patch somewhere nearby."""
    x = ink.clone()
    H, W = x.shape
    nz = torch.nonzero(x > 0.05)
    if len(nz) == 0:
        return x
    cy, cx = nz[rng.integers(len(nz))].tolist()
    mode = rng.integers(3)
    k = int(rng.integers(1, 7)) * (1 if rng.random() < 0.5 else -1)
    if mode == 0:
        w = int(rng.integers(2, 11))
        r0 = max(0, min(H - w, cy - w // 2))
        x[r0:r0 + w] = _push(x[r0:r0 + w], k)
    elif mode == 1:
        w = int(rng.integers(2, 11))
        c0 = max(0, min(W - w, cx - w // 2))
        x[:, c0:c0 + w] = _push(x[:, c0:c0 + w].T, k).T
    else:
        r = rng.uniform(2, 7)
        ys, xs = torch.arange(H, device=x.device)[:, None], torch.arange(W, device=x.device)[None]
        m = ((ys - cy) ** 2 + (xs - cx) ** 2) <= r * r
        dy = int(rng.integers(-6, 7))
        x = x * ~m + _push(_push(x * m, k).T, dy).T
    return x


def collapse(ink, rng, max_offset=10, kinds=KINDS):
    """Push all the ink together into one fresh deposit (of one of `kinds`) near where it was."""
    H, W = ink.shape
    cy, cx = center_of_mass(ink.cpu())
    cy = min(max(cy + rng.uniform(-max_offset, max_offset), 12), H - 12)
    cx = min(max(cx + rng.uniform(-max_offset, max_offset), 12), W - 12)
    name = list(kinds)[rng.integers(len(kinds))]
    return torch.as_tensor(kinds[name](H, W, cy, cx, rng, float(ink.sum())), dtype=ink.dtype, device=ink.device)


def _mix(h, stay, stay_h, arrived, arrived_h):
    """Memory where ink lands: the ink-weighted mix of what stayed and what arrived."""
    tot = stay + arrived
    return torch.where(tot > 1e-9, (stay_h + arrived_h) / tot.clamp_min(1e-12), h)


def _result(h, moved, memory):
    return moved if memory == "move" else torch.zeros_like(h) if memory == "zero" else h


def drag(ink, h, rng, memory="move", steps=None, radius=None, strength=0.6):
    """The demo's smudge tool: drag a brush along a wandering path; each step, a share of the ink under
    the brush moves one site along. Ink that would leave the grid stays put. h can be None for ink alone."""
    x, hh = ink.clone(), (h.clone() if h is not None else None)
    H, W = x.shape
    nz = torch.nonzero(x > 0.05)
    if len(nz) == 0:
        return x, h
    cy, cx = nz[rng.integers(len(nz))].tolist()
    r = radius if radius is not None else rng.uniform(1.5, 7.0)
    n = steps if steps is not None else int(rng.integers(3, 21))
    ang = rng.uniform(0, 2 * math.pi)
    ys, xs = torch.arange(H, device=x.device)[:, None], torch.arange(W, device=x.device)[None]
    for _ in range(n):
        ang += rng.normal(0, 0.4)
        sy, sx = int(round(math.sin(ang))), int(round(math.cos(ang)))
        if sy == 0 and sx == 0:
            continue
        m = (((ys - cy) ** 2 + (xs - cx) ** 2) <= r * r) & (ys + sy >= 0) & (ys + sy < H) & (xs + sx >= 0) & (xs + sx < W)
        amt = x * m * strength
        stay, arrived = x - amt, torch.roll(amt, (sy, sx), (0, 1))
        if memory == "move":
            hh = _mix(hh, stay, hh * stay, arrived, torch.roll(hh * amt, (sy, sx), (1, 2)))
        x = stay + arrived
        cy, cx = min(max(cy + sy, 0), H - 1), min(max(cx + sx, 0), W - 1)
    return x, _result(h, hh, memory)


def stir(ink, h, rng, memory="move"):
    """Many drags in a row."""
    for _ in range(int(rng.integers(4, 13))):
        ink, h = drag(ink, h, rng, memory)
    return ink, h


def blur(ink, h, rng, memory="move", sigma=None):
    """Spread the ink into fuzz with a wide Gaussian blur."""
    s = sigma if sigma is not None else rng.uniform(2, 8)
    k = int(3 * s) * 2 + 1
    g = torch.exp(-(torch.arange(k, device=ink.device, dtype=ink.dtype) - k // 2) ** 2 / (2 * s * s))
    g = g / g.sum()

    def b(t):  # (N, H, W)
        t = F.conv2d(t[:, None], g.view(1, 1, 1, k), padding=(0, k // 2))
        return F.conv2d(t, g.view(1, 1, k, 1), padding=(k // 2, 0))[:, 0]

    x = b(ink[None])[0]
    x = x * (ink.sum() / x.sum().clamp_min(1e-12))  # put back what fell off the edge
    moved = h
    if memory == "move":
        bx = b(ink[None])
        moved = torch.where(bx > 1e-6, b(h * ink[None]) / bx.clamp_min(1e-12), h)
    return x, _result(h, moved, memory)


def scatter(ink, h, rng, memory="move"):
    """Throw a share of each site's ink to a random site up to 2-10 away."""
    H, W = ink.shape
    D = int(rng.integers(2, 11))
    frac = float(rng.uniform(0.3, 1.0))
    dev = ink.device
    gen = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30)))
    ty = (torch.arange(H, device=dev)[:, None] + torch.randint(-D, D + 1, (H, W), device=dev, generator=gen)).clamp(0, H - 1)
    tx = (torch.arange(W, device=dev)[None] + torch.randint(-D, D + 1, (H, W), device=dev, generator=gen)).clamp(0, W - 1)
    amt = ink * frac
    stay = ink - amt
    idx = (ty * W + tx).flatten()
    arrived = torch.zeros(H * W, device=dev, dtype=ink.dtype).index_add_(0, idx, amt.flatten()).view(H, W)
    moved = h
    if memory == "move":
        C = h.shape[0]
        arrived_h = torch.zeros(C, H * W, device=dev, dtype=h.dtype).index_add_(1, idx, (h * amt).reshape(C, -1))
        moved = _mix(h, stay, h * stay, arrived, arrived_h.view(C, H, W))
    return stay + arrived, _result(h, moved, memory)
