"""Check that the rule moves ink the way it should, trained or not.

    python verify.py                                   # a random rule
    python verify.py runs/honeybee_32_1.0/model.pt

  - ink only moves to a neighbour, and never off the grid
  - empty paper stays empty
  - ink never goes negative, and the total stays the same over thousands of ticks
  - two deposits far apart evolve exactly as they would alone, until they can reach each other
"""
import argparse

import numpy as np
import torch

from inknca.data import blob
from inknca.model import InkNCA, fire_masks, load


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", help="a model.pt (default: a random rule)")
    ap.add_argument("--ticks", type=int, default=5000)
    ap.add_argument("--fire", type=float, default=0.5)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ckpt:
        model, ck = load(args.ckpt, dev)
        budget = float(ck["budget"])
    else:
        torch.manual_seed(0)
        model = InkNCA().to(dev).eval()
        torch.nn.init.normal_(model.fc2.weight, std=0.3)  # a rule that actually does something
        budget = 250.0
    rng = np.random.default_rng(0)
    ok = True

    # A single unit of ink, at corners, edges and the middle, with random memory around it.
    H = W = 24
    for py, px in [(0, 0), (0, 12), (12, 12), (23, 23), (23, 5)]:
        ink = torch.zeros(1, 1, H, W, device=dev)
        ink[0, 0, py, px] = 1.0
        new, _ = model.step(ink, torch.randn(1, model.hidden, H, W, device=dev))
        outside = new.clone()
        outside[0, 0, max(py - 1, 0):py + 2, max(px - 1, 0):px + 2] = 0
        ok &= check(f"ink from ({py},{px}) stays within one site and on the grid",
                    float(outside.abs().max()) == 0 and abs(float(new.sum()) - 1) < 1e-6,
                    f"(outside the 3x3: {float(outside.abs().max()):.1e}, total {float(new.sum()):.7f})")

    ink = torch.zeros(1, 1, 32, 32, device=dev)
    h = model.blank_memory(ink)
    for _ in range(50):
        ink, h = model.step(ink, h)
    ok &= check("empty paper stays empty", float(ink.abs().max()) == 0 and float(h.abs().max()) == 0)

    # Float32 rounding adds up (about 1e-4 of the total over 10k ticks); float64 shows the rule itself is exact.
    H = W = 64
    dep = torch.as_tensor(blob(H, W, 32, 32, rng, budget))
    for dtype, tol in [(torch.float32, 1e-3), (torch.float64, 1e-12)]:
        m = model.to(dtype)
        ink = dep.to(dev, dtype)[None, None]
        h = m.blank_memory(ink)
        gen = torch.Generator(device=dev).manual_seed(0)
        low, drift = 0.0, 0.0
        for _ in range(args.ticks):
            ink, h = m.step(ink, h, fire_masks(gen, (1, 1, H, W), args.fire, dev))
            low = min(low, float(ink.min())) if torch.isfinite(ink).all() else float("-inf")
            d = abs(float(ink.sum()) - budget) / budget
            drift = max(drift, d) if np.isfinite(d) else float("inf")
        name = str(dtype).split(".")[1]
        ok &= check(f"ink never negative ({name}, {args.ticks} ticks)", low >= 0, f"(lowest {low:.2e})")
        ok &= check(f"total ink unchanged ({name})", drift < tol, f"(largest relative change {drift:.2e})")
        ok &= check(f"memory finite ({name})", bool(torch.isfinite(h).all()))
    model.float()

    # Ink and memory spread at most one site per tick, so deposits a gap g apart can't affect each other
    # for g // 2 - 1 ticks: run them together and alone, with the same firing pattern, and compare.
    H, W = 48, 160
    a = torch.as_tensor(blob(H, W, 24, 30, rng, budget / 2), dtype=torch.float32)
    b = torch.as_tensor(blob(H, W, 24, 130, rng, budget / 2), dtype=torch.float32)
    cols = lambda x: torch.nonzero(x.sum(0)).flatten()
    gap = int(cols(b).min() - cols(a).max())
    runs = {}
    for key, x in {"A": a, "B": b, "AB": a + b}.items():
        ink = x.to(dev)[None, None]
        h = model.blank_memory(ink)
        gen = torch.Generator(device=dev).manual_seed(1)
        runs[key] = []
        for _ in range(gap):
            ink, h = model.step(ink, h, fire_masks(gen, (1, 1, H, W), args.fire, dev))
            runs[key].append((ink.clone(), h.clone()))
    safe = gap // 2 - 1
    di = [float((runs["AB"][t][0] - runs["A"][t][0] - runs["B"][t][0]).abs().max()) for t in range(gap)]
    dm = [float((runs["AB"][t][1] - runs["A"][t][1] - runs["B"][t][1]).abs().max()) for t in range(gap)]
    first = next((t + 1 for t in range(gap) if di[t] > 0 or dm[t] > 0), None)
    ok &= check("far deposits evolve independently until they can meet", max(di[:safe]) < 1e-5 and max(dm[:safe]) < 1e-4,
                f"(gap {gap}, independent for at least {safe} ticks, first difference at tick {first})")

    print("\nall checks passed" if ok else "\nsome checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
