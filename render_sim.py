"""Render a simulation frame (or a series of frames) as PNG, for figures.

    python render_sim.py                                         # bee 1.0, one blob, tick 0, 96x96
    python render_sim.py --ticks 300
    python render_sim.py --model "lizard 1.1" --type close --shape scribble --ticks 1000
    python render_sim.py --type far --sep 60 --size 72x160 --ticks 3000
    python render_sim.py --shape round --width 3                 # one symmetric Gaussian
    python render_sim.py --series 0 300 10 --out writeup/figures/forming      # z001.png (tick 0) ... z031.png (tick 300)
    python render_sim.py --damage drag@300 --damage blur@600 --series 0 1500 25

--model is "bee 1.0", "bee 1.1", "lizard 1.0", "lizard 1.1" or a path to a checkpoint. The starting deposit
is one of the training types: a single deposit, a close group of 2-3 sharing the ink, or a far pair. The
canvas has walls, as in training. The image shows the ink, or with --channel K one memory channel in the
demo's colours, at --scale pixels per site.

--damage TYPE@TICK (repeatable) disturbs the ink once TICK ticks have run, so a frame at that tick already
shows it. drag, stir, blur and scatter treat memory as --memory says; smudge and collapse leave it in place.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

from inknca.damage import blur, collapse, drag, scatter, smudge, stir
from inknca.data import KINDS, split_deposit
from inknca.model import fire_masks, load
from inknca.viz import render_ink

RUNS = {"bee 1.0": "honeybee_32_1.0", "bee 1.1": "honeybee_32_1.1",
        "lizard 1.0": "lizard_40_1.0", "lizard 1.1": "lizard_32_1.1"}

DAMAGE = {  # f(ink (H, W), memory (C, H, W), rng, memory mode) -> (ink, memory)
    "drag": drag, "stir": stir, "blur": blur, "scatter": scatter,
    "smudge": lambda x, h, rng, mode: (smudge(x, rng), h),
    "collapse": lambda x, h, rng, mode: (collapse(x, rng), h),
}


def channel_colour(k, n, negative=False):
    """The demo's colour for memory channel k of n: hue (k-1)/n for positive values, a fifth of a turn
    further for negative ones (colour() in web/src/engine/Engine.ts)."""
    hh = (((k - 1) / n + (0.2 if negative else 0)) % 1) * 6
    s, v = 220 / 255, 230
    i, f = int(hh) % 6, hh - int(hh)
    p, q, u = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v, u, p), (q, v, p), (p, v, u), (p, q, v), (u, p, v), (v, p, q)][i]


def render_channel(hv, k, n, hclip):
    """A memory channel as the demo draws it: its colour, as opaque as |value| / hclip, over white."""
    a = np.clip(np.abs(hv) / hclip, 0, 1)[..., None]
    col = np.where((hv < 0)[..., None], np.array(channel_colour(k, n, True), dtype=np.float32),
                   np.array(channel_colour(k, n), dtype=np.float32))
    return np.round(a * col + (1 - a) * 255).astype(np.uint8)


def round_deposit(width):
    """One round Gaussian centred exactly on a site, so it is symmetric (not a training shape)."""
    def fn(H, W, cy, cx, rng, budget):
        g = np.exp(-((np.arange(H)[:, None] - round(cy)) ** 2 + (np.arange(W)[None, :] - round(cx)) ** 2) / (2 * width ** 2))
        g[g < 1e-3] = 0
        return g * (budget / g.sum())
    return fn


def parse_damage(spec):
    kind, at, tick = spec.partition("@")
    if kind not in DAMAGE or not at or not tick.isdigit():
        raise argparse.ArgumentTypeError(f"expected TYPE@TICK with TYPE one of {', '.join(DAMAGE)}, got {spec!r}")
    return int(tick), kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bee 1.0", help=", ".join(RUNS) + ", or a checkpoint path")
    ap.add_argument("--type", choices=["single", "close", "far"], default="single", help="starting deposit")
    ap.add_argument("--shape", choices=sorted(KINDS) + ["round"], default="blob", help="shape of each deposit")
    ap.add_argument("--width", type=float, default=2.0, help="round: standard deviation in sites")
    ap.add_argument("--ticks", type=int, default=0, help="ticks to run before rendering")
    ap.add_argument("--size", default="96x96", help="canvas as HEIGHTxWIDTH")
    ap.add_argument("--frac", type=float, default=1.0, help="single/close: ink as a share of the budget")
    ap.add_argument("--far-frac", type=float, default=0.5, help="far: ink in each deposit as a share of the budget")
    ap.add_argument("--sep", type=float, default=48.0, help="far: distance between the two deposits")
    ap.add_argument("--seed", type=int, default=0, help="seeds the deposit and the firing pattern")
    ap.add_argument("--scale", type=int, default=4, help="pixels per site")
    ap.add_argument("--channel", type=int, default=0, help="0 = the ink; K = memory channel K (from 1)")
    ap.add_argument("--series", type=int, nargs=3, metavar=("START", "END", "STEP"),
                    help="a frame every STEP ticks from START to END, into the folder --out as z001.png, z002.png, ...")
    ap.add_argument("--damage", type=parse_damage, action="append", default=[], metavar="TYPE@TICK",
                    help="disturb the ink after TICK ticks (repeatable): " + ", ".join(DAMAGE))
    ap.add_argument("--memory", choices=["move", "keep", "zero"], default="move",
                    help="drag/stir/blur/scatter: memory moves with the ink, stays put, or is wiped")
    ap.add_argument("--out", help="output file, or folder with --series (default: under writeup/figures/)")
    args = ap.parse_args()
    if args.series and not (0 <= args.series[0] <= args.series[1] and args.series[2] >= 1):
        ap.error("--series needs 0 <= START <= END and STEP >= 1")

    H, W = (int(v) for v in args.size.lower().split("x"))
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    path = args.model if args.model.endswith(".pt") else f"runs/{RUNS[args.model]}/model.pt"
    model, ck = load(path, dev)
    if not 0 <= args.channel <= model.hidden:
        ap.error(f"--channel must be 0 (ink) or 1-{model.hidden} for this model")
    budget, fire = float(ck["budget"]), ck["fire"]

    rng = np.random.default_rng(args.seed)
    fn = round_deposit(args.width) if args.shape == "round" else KINDS[args.shape]
    cy, cx = H / 2, W / 2
    if args.type == "single":
        ink0 = fn(H, W, cy, cx, rng, budget * args.frac)
    elif args.type == "close":  # 2-3 deposits no more than 36 apart, centred together on the middle
        ink0 = split_deposit(H, W, rng, budget * args.frac, cy, cx, max_apart=36, kinds={args.shape: fn}).numpy()
    else:
        ink0 = (fn(H, W, cy, cx - args.sep / 2, rng, budget * args.far_frac)
                + fn(H, W, cy, cx + args.sep / 2, rng, budget * args.far_frac))
    ink = torch.as_tensor(np.asarray(ink0), dtype=torch.float32)[None, None].to(dev)
    h = model.blank_memory(ink)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    damage_rng = np.random.default_rng(args.seed + 1)  # its own stream, so adding damage doesn't change the deposit
    pending = sorted(args.damage)
    t = 0

    @torch.no_grad()
    def advance(to):
        """Run to tick `to`, applying each disturbance when its tick comes (including tick `to`)."""
        nonlocal ink, h, t
        while True:
            while pending and pending[0][0] == t:
                kind = pending.pop(0)[1]
                x, hh = DAMAGE[kind](ink[0, 0], h[0], damage_rng, args.memory)
                ink, h = x[None, None], hh[None]
                print(f"  tick {t}: {kind}")
            if t >= to:
                return
            ink, h = model.step(ink, h, fire_masks(gen, (1, 1, H, W), fire, dev))
            t += 1

    def save(out):
        if args.channel:
            img = render_channel(h[0, args.channel - 1].float().cpu().numpy(), args.channel, model.hidden, model.hclip)
        else:
            img = render_ink(ink[0, 0].cpu().numpy())
        Image.fromarray(img).resize((W * args.scale, H * args.scale), Image.NEAREST).save(out)

    def describe():
        total = float(ink.sum())
        return f"{path}, {args.type} {args.shape}, tick {t}, {H}x{W}, ink {total:.1f} ({total / budget:.2f}x budget)"

    tag = os.path.basename(os.path.dirname(path)) + f"_{args.type}_{args.shape}" + (f"_ch{args.channel}" if args.channel else "")
    if args.series:
        start, end, step = args.series
        ticks = list(range(start, end + 1, step))
        folder = args.out or f"writeup/figures/sim_{tag}_series"
        os.makedirs(folder, exist_ok=True)
        digits = max(3, len(str(len(ticks))))
        for n, tick in enumerate(ticks, 1):
            advance(tick)
            save(os.path.join(folder, f"z{n:0{digits}d}.png"))
        print(f"{folder}/: {len(ticks)} frames, ticks {start}-{ticks[-1]} every {step}; last: {describe()}")
    else:
        advance(args.ticks)
        out = args.out or f"writeup/figures/sim_{tag}_t{args.ticks}.png"
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        save(out)
        print(f"{out}: {describe()}")


if __name__ == "__main__":
    main()
