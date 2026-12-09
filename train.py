"""Train cmds

    python train.py --target targets/honeybee_32.png                       # recipe 1.0
    python train.py --target targets/lizard_1f98e.png --target-size 40
    python train.py --recipe 1.1 --target targets/honeybee_32.png          # 14 memory channels
    python train.py --resume runs/honeybee_32_1.0/state.pt                 # carry on after a stop
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from inknca import data
from inknca.damage import blur, collapse, drag, scatter, smudge, stir
from inknca.data import center_of_mass, load_target, place_target, placement_range, random_deposit, split_deposit
from inknca.model import InkNCA, fire_masks

RECIPES = {"1.0": dict(hidden=16), "1.1": dict(hidden=14)}

S = dict(
    # the rule
    width=256,           # hidden layer of the update network
    hclip=4.0,           # memory is clipped to [-4, 4]
    fire=0.5,            # chance that a site updates on a given tick
    # optimisation
    lr=1e-3,             # cosine schedule down to 5% after a 200-iteration warm-up
    spike=5.0,           # skip an update whose loss jumps above 5x the running average
    # pool and batch
    size=96, pool=1024, batch=32,
    fresh=4,             # fresh deposits per batch, replacing the worst samples that have been around a while
    min_age=6,
    reset=1.0,           # samples whose loss exceeds this are replaced
    damage=4,            # finished samples disturbed per batch
    hold=4,              # finished samples restarted from the target, blurred, and asked to sharpen it again
    hold_blur=(0.5, 2.0),
    age_every=4, age_n=8, age_ticks=300,  # run a few pool samples on without gradients, so images get old
    # rollouts
    ticks=(64, 112), long_ticks=(96, 160),
    long_from=0.65,      # share of the run after which rollouts are long
    loss_times=4,        # score the rollout at 4 times in its second half
    # starts
    frac=(0.25, 1.3),    # ink as a share of the target's own; the target is faded (or darkened) to match
    split=0.5,           # share of starts with the ink split over 2-3 deposits
    merge_max=36.0,      # no two further apart than this (they are scored against one image)
    far=0.25,            # share of split starts that are instead two deposits at least far_min apart,
    far_min=48.0,        # each scored against its own faded image
    far_frac=(0.35, 0.8),
    stroke_max=90.0,     # longest pen stroke
    curriculum=0.4,      # share of the run over which fractions, strokes, splits and disturbances widen
    # loss
    detail=4.0,          # pixels on the target's edges weigh up to 5x
    frac_floor=0.25,     # errors are divided by the squared ink fraction, at least this
    pyramid=2.4, levels=5,  # error per scale (Laplacian pyramid), relative to the target at that scale
    old_steps=400, old_weight=2.0,  # undisturbed samples this old count double
    finished_loss=0.01,  # and below this loss they count as finished: the drift penalty applies
    drift=0.3,           # penalty on a finished image's centre of mass moving during the rollout
    leash=0.5, leash_radius=4, leash_eps=1e-3,  # penalty on memory more than 4 sites from any ink
)


def gauss_blur(x, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r)), k.view(1, 1, -1, 1), padding=(r, 0))


def bands(x, levels):
    out = []
    for _ in range(levels):
        p = F.avg_pool2d(x, 2)
        out.append(x - F.interpolate(p, scale_factor=2, mode="nearest"))
        x = p
    return out + [x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=RECIPES, default="1.0")
    ap.add_argument("--target", default="targets/honeybee_32.png")
    ap.add_argument("--target-size", type=int, default=32, help="target canvas in sites")
    ap.add_argument("--out", help="default: runs/<target>_<size>_<recipe>")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=S["batch"])
    ap.add_argument("--pool", type=int, default=S["pool"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="a state.pt: carry on exactly where that run stopped")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this iteration (resume later)")
    args = ap.parse_args()
    s = {**S, **RECIPES[args.recipe], "batch": args.batch, "pool": args.pool}
    name = os.path.splitext(os.path.basename(args.target))[0].split("_")[0]
    out = args.out or f"runs/{name}_{args.target_size}_{args.recipe}"
    os.makedirs(out, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    target = load_target(args.target, args.target_size)
    budget = float(target.sum())
    H = W = s["size"]
    B = s["batch"]
    config = dict(hidden=s["hidden"], width=s["width"], hclip=s["hclip"])
    model = InkNCA(**config).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200) * (
        0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(i, args.iters) / args.iters))))

    def progress(it):  # 0 -> 1 over the curriculum
        return min(1.0, it / (s["curriculum"] * args.iters))

    # ---------------------------------------------------------------- starts

    def new_sample(it):
        """A fresh start: (ink, target canvas, images), where images = [[cy, cx, frac], [cy, cx, frac]]
        says where each target image sits and how faded it is (frac 0: no second image)."""
        p = progress(it)
        data.stroke_max = 36.0 + (s["stroke_max"] - 36.0) * p
        lo = 0.9 + (s["frac"][0] - 0.9) * p  # starts near the full budget and widens
        hi = 1.1 + (s["frac"][1] - 1.1) * p
        frac = float(rng.uniform(lo, hi))
        split = s["split"] * p
        images = torch.zeros(2, 3)
        y0, y1, x0, x1 = placement_range(target, H, W, margin=3)
        if rng.random() < split and rng.random() < s["far"]:
            for _ in range(200):
                fa, fb = rng.uniform(*s["far_frac"], size=2)
                pa = rng.uniform(y0, y1), rng.uniform(x0, x1)
                pb = rng.uniform(y0, y1), rng.uniform(x0, x1)
                if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) < s["far_min"]:
                    continue
                ia, ib = random_deposit(H, W, rng, budget * fa, *pa), random_deposit(H, W, rng, budget * fb, *pb)
                ca, cb = center_of_mass(ia), center_of_mass(ib)
                if np.hypot(ca[0] - cb[0], ca[1] - cb[1]) < s["far_min"]:
                    continue
                try:
                    tgt = place_target(target, H, W, *ca) * fa + place_target(target, H, W, *cb) * fb
                except ValueError:
                    continue
                images[0], images[1] = torch.tensor([*ca, fa]), torch.tensor([*cb, fb])
                return ia + ib, tgt, images
        while True:
            cy, cx = rng.uniform(y0, y1), rng.uniform(x0, x1)
            if rng.random() < split:
                ink = split_deposit(H, W, rng, budget * frac, cy, cx, max_apart=s["merge_max"])
            else:
                ink = random_deposit(H, W, rng, budget * frac, cy, cx)
            c = center_of_mass(ink)
            try:
                tgt = place_target(target, H, W, *c) * frac
            except ValueError:
                continue
            images[0] = torch.tensor([*c, frac])
            return ink, tgt, images

    def follow_ink(ink, tgt, images):
        """Move each target image onto the ink it is made of. Two images each follow the ink nearer to them,
        unless that would bring them closer than 3/4 of far_min (following merging ink would reward the merge)."""
        gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32),
                                indexing="ij")
        for k in range(ink.shape[0]):
            a = ink[k, 0].cpu()
            try:
                if images[k, 1, 2] <= 0:
                    c = center_of_mass(a)
                    tgt[k, 0] = place_target(target, H, W, *c).to(dev) * float(images[k, 0, 2])
                    images[k, 0, :2] = torch.tensor(c)
                    continue
                d = [(gy - images[k, j, 0]) ** 2 + (gx - images[k, j, 1]) ** 2 for j in range(2)]
                parts = [a * (d[0] <= d[1]).float(), a * (d[0] > d[1]).float()]
                cs = [center_of_mass(parts[j]) if parts[j].sum() > 1e-3 else tuple(images[k, j, :2].tolist())
                      for j in range(2)]
                if np.hypot(cs[0][0] - cs[1][0], cs[0][1] - cs[1][1]) < 0.75 * s["far_min"]:
                    continue
                tgt[k, 0] = sum(place_target(target, H, W, *cs[j]) * float(images[k, j, 2]) for j in range(2)).to(dev)
                for j in range(2):
                    images[k, j, :2] = torch.tensor(cs[j])
            except ValueError:
                pass
        return tgt

    def disturb(k, ink, h, tgt, images, p):
        """Move sample k's ink around. Memory travels with the ink, stays put or is wiped; heavy
        disturbances (stirring, blurring into fuzz, scattering) and moving memory ramp in."""
        u = rng.random()
        memory = "move" if u < 0.6 * p else ("zero" if u < 0.6 * p + 0.1 else "keep")
        if rng.random() < 0.45 * p:
            f = [stir, blur, scatter][rng.integers(3)]
            ink[k, 0], h[k] = f(ink[k, 0], h[k], rng, memory)
            return
        op = rng.random()
        if op < 0.6:
            ink[k, 0], h[k] = drag(ink[k, 0], h[k], rng, memory)
        elif op < 0.8:
            ink[k, 0] = smudge(ink[k, 0], rng)
        else:  # push everything into one blob: the image should form again around it
            c = collapse(ink[k, 0], rng)
            try:
                fr = float(tgt[k].sum()) / budget
                cc = center_of_mass(c.cpu())
                tgt[k, 0] = place_target(target, H, W, *cc).to(dev) * fr
                ink[k, 0] = c
                images[k] = torch.tensor([[*cc, fr], [0.0, 0.0, 0.0]])
            except ValueError:
                ink[k, 0] = drag(ink[k, 0], h[k], rng, "keep")[0]

    # ---------------------------------------------------------------- loss

    def image_loss(ink, tgt):
        """Squared error, with extra weight on the target's edges, plus an edge term. Divided by the squared
        ink fraction so faded images count as much as full ones."""
        frac = (tgt.sum((1, 2, 3)) / budget).clamp_min(s["frac_floor"])
        dv = (tgt[..., 1:, :] - tgt[..., :-1, :]).abs()
        dh = (tgt[..., :, 1:] - tgt[..., :, :-1]).abs()
        g = (F.pad(dv, (0, 0, 0, 1)) + F.pad(dh, (0, 1, 0, 0))
             + F.pad(dv, (0, 0, 1, 0)) + F.pad(dh, (1, 0, 0, 0)))
        weight = 1 + s["detail"] * g / g.amax((1, 2, 3), keepdim=True).clamp_min(1e-6)
        loss = (weight * (ink - tgt) ** 2).mean((1, 2, 3))
        d = ink - tgt
        loss = loss + 0.5 * (((d[..., 1:, :] - d[..., :-1, :]) ** 2).mean((1, 2, 3)) +
                             ((d[..., :, 1:] - d[..., :, :-1]) ** 2).mean((1, 2, 3)))
        return loss / frac ** 2

    def train_loss(ink, tgt):
        """image_loss plus the multi-scale term."""
        loss = image_loss(ink, tgt)
        r = torch.stack([(bd ** 2).mean((1, 2, 3)) / (bt ** 2).mean((1, 2, 3)).clamp_min(1e-10)
                         for bd, bt in zip(bands(ink - tgt, s["levels"]), bands(tgt, s["levels"]))])
        return loss + s["pyramid"] * r.mean(0)

    def leash(ink, h):
        """Memory far from any ink, as a share of the clip: empty paper should stay blank."""
        r = s["leash_radius"]
        near = F.max_pool2d((ink > s["leash_eps"]).float(), 2 * r + 1, stride=1, padding=r)
        return s["leash"] * ((h.abs() / s["hclip"]) * (1 - near)).mean((1, 2, 3))

    ys = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
    xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W)

    def com(ink):
        m = ink.sum((1, 2, 3)).clamp_min(1e-6)
        return torch.stack([(ink * ys).sum((1, 2, 3)) / m, (ink * xs).sum((1, 2, 3)) / m], 1)

    # ---------------------------------------------------------------- pool, log, state

    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(state["model"])
        start = state["iter"]
    pool = [new_sample(start) for _ in range(s["pool"])]
    pool_ink = torch.stack([p[0] for p in pool])[:, None].to(dev)
    pool_tgt = torch.stack([p[1] for p in pool])[:, None].to(dev)
    pool_images = torch.stack([p[2] for p in pool])  # stays on the CPU
    pool_h = torch.zeros(s["pool"], s["hidden"], H, W, device=dev)
    pool_age = torch.zeros(s["pool"], device=dev)    # iterations spent in the pool
    pool_ticks = torch.zeros(s["pool"], device=dev)  # ticks simulated since the start
    ema, skipped, streak, t0 = None, 0, 0, time.time()
    if args.resume:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        for buf, k in [(pool_ink, "ink"), (pool_tgt, "tgt"), (pool_images, "images"), (pool_h, "h"),
                       (pool_age, "age"), (pool_ticks, "ticks")]:
            buf.copy_(state["pool"][k])
        rng.bit_generator.state = state["rng"]
        gen.set_state(state["gen"].cpu())
        torch.set_rng_state(state["torch_rng"].cpu())
        ema, skipped, streak = state["ema"], state["skipped"], state["streak"]
        t0 -= state["sec"]
        print(f"resuming at iteration {start}", flush=True)

    log_path = os.path.join(out, "train_log.csv")
    if start:  # drop rows logged after the saved state
        with open(log_path) as f:
            rows = [r for r in csv.reader(f) if not r[0].isdigit() or int(r[0]) < start]
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["iter", "loss", "fresh_loss", "ink_total_err", "lr", "sec"])
        with open(os.path.join(out, "args.json"), "w") as f:
            json.dump({**vars(args), **s, "budget": budget}, f, indent=1)
    log = open(log_path, "a", newline="")

    def save(it_done):
        ck = {"model": model.state_dict(), "config": config, "iter": it_done, "recipe": args.recipe,
              "target": args.target, "target_img": torch.as_tensor(target), "budget": budget, "fire": s["fire"],
              "size": H}
        torch.save(ck, os.path.join(out, f"ckpt_{it_done:06d}.pt"))
        torch.save(ck, os.path.join(out, "model.pt"))
        state = {"model": model.state_dict(), "iter": it_done, "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "pool": dict(ink=pool_ink, tgt=pool_tgt, images=pool_images, h=pool_h, age=pool_age, ticks=pool_ticks),
                 "rng": rng.bit_generator.state, "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
                 "ema": ema, "skipped": skipped, "streak": streak, "sec": time.time() - t0}
        torch.save(state, os.path.join(out, "state.pt.tmp"))  # then renamed, so a crash mid-save loses nothing
        os.replace(os.path.join(out, "state.pt.tmp"), os.path.join(out, "state.pt"))

    # ---------------------------------------------------------------- training

    for it in range(start, args.iters):
        p = progress(it)
        idx = torch.as_tensor(rng.choice(s["pool"], B, replace=False), device=dev)
        ink, h, tgt = pool_ink[idx].clone(), pool_h[idx].clone(), pool_tgt[idx].clone()
        images = pool_images[idx.cpu()].clone()
        age, ticks = pool_age[idx].clone(), pool_ticks[idx].clone()

        # Order the batch: the samples to replace first (the worst of those seen at least min_age times),
        # then the rest from worst to best, so the most finished come last.
        with torch.no_grad():
            per = image_loss(ink, tgt)
        score = torch.where(age >= s["min_age"], per, -1.0 + age / 1e6)
        worst = torch.argsort(score, descending=True)[:s["fresh"]]
        rest = [k for k in torch.argsort(per, descending=True).tolist() if k not in worst.tolist()]
        order = torch.cat([worst, torch.as_tensor(rest, device=dev, dtype=worst.dtype)])
        ink, h, tgt, age, ticks = ink[order], h[order], tgt[order], age[order], ticks[order]
        images = images[order.cpu()]
        for k in range(s["fresh"]):
            i, t, im = new_sample(it)
            ink[k, 0], tgt[k, 0], h[k], age[k], ticks[k], images[k] = i.to(dev), t.to(dev), 0, 0, 0, im

        # Disturb the most finished samples (none until images exist: the count ramps up).
        damaged = torch.zeros(B, dtype=torch.bool, device=dev)
        damaged[:s["fresh"]] = True
        n_damage = int(round(s["damage"] * min(1.0, 2 * p)))
        for k in range(B - n_damage, B):
            damaged[k] = True
            disturb(k, ink, h, tgt, images, p)

        with torch.no_grad():
            tgt = follow_ink(ink, tgt, images)
        # Old undisturbed samples are holding an image. A few of the best restart from the target, blurred.
        old = ~damaged & (ticks >= s["old_steps"])
        held = torch.zeros_like(damaged)
        with torch.no_grad():
            for k in [k for k in range(B) if old[k]][-s["hold"]:]:
                img = gauss_blur(tgt[k:k + 1], float(rng.uniform(*s["hold_blur"])))
                ink[k] = img[0] * (ink[k].sum() / img.sum().clamp_min(1e-6))
                held[k] = True
            finished = (old & (image_loss(ink, tgt) < s["finished_loss"])) | held
        weight = torch.where(old, torch.full((B,), s["old_weight"], device=dev), torch.ones(B, device=dev))
        c0 = com(ink).detach()
        drift_w = s["drift"] * p

        def drift(ink):  # how far a finished image's centre of mass moved: Huber, capped at 2 sites
            if drift_w <= 0:
                return 0.0
            d = (com(ink) - c0).pow(2).sum(1).add(1e-12).sqrt().clamp(max=2.0)
            return drift_w * torch.where(d < 0.5, d ** 2, d - 0.25) * finished.float()

        lo, hi = s["long_ticks"] if it >= s["long_from"] * args.iters else s["ticks"]
        T = int(rng.integers(lo, hi + 1))
        n = s["loss_times"]
        score_at = {T - j * (T // 2) // (n - 1) for j in range(n)}
        acc = 0.0
        for t in range(1, T + 1):
            fire = fire_masks(gen, (B, 1, H, W), s["fire"], dev)
            ink, h = torch.utils.checkpoint.checkpoint(model.step, ink, h, fire, use_reentrant=False)
            if t in score_at and t != T:
                acc = acc + train_loss(ink, tgt) + drift(ink) + leash(ink, h)
        per_sample = (acc + train_loss(ink, tgt) + drift(ink) + leash(ink, h)) / len(score_at)
        loss = (per_sample * weight).sum() / weight.sum()

        lv = loss.item()
        # Skip spikes, but never more than 10 in a row: the running average follows the loss regardless.
        spike = not np.isfinite(lv) or (ema is not None and it > 200 and lv > s["spike"] * ema and streak < 10)
        streak = streak + 1 if spike else 0
        opt.zero_grad()
        if spike:
            skipped += 1
        else:
            loss.backward()
            for prm in model.parameters():  # each weight tensor's gradient scaled to length 1
                prm.grad /= prm.grad.norm() + 1e-8
            opt.step()
        if np.isfinite(lv):
            ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        sched.step()

        with torch.no_grad():
            per = image_loss(ink, tgt)
            bad = (per > s["reset"]) | ~torch.isfinite(per)
            ticks = ticks + T
            for k in torch.nonzero(bad).flatten().tolist():
                i, t, im = new_sample(it)
                ink[k, 0], tgt[k, 0], h[k], age[k], ticks[k], images[k] = i.to(dev), t.to(dev), 0, 0, 0, im
            back = idx[order]
            pool_images[back.cpu()] = images
            pool_ink[back], pool_h[back], pool_tgt[back] = ink.detach(), h.detach(), tgt
            pool_age[back], pool_ticks[back] = age + 1, ticks
            ink_err = float(((ink.sum((1, 2, 3)) - tgt.sum((1, 2, 3))).abs() / budget).max())

            if it % s["age_every"] == 0:
                a = torch.as_tensor(rng.choice(s["pool"], s["age_n"], replace=False), device=dev)
                ai, ah = pool_ink[a], pool_h[a]
                for _ in range(s["age_ticks"]):
                    ai, ah = model.step(ai, ah, fire_masks(gen, (s["age_n"], 1, H, W), s["fire"], dev))
                pool_ink[a], pool_h[a] = ai, ah
                pool_ticks[a] += s["age_ticks"]

        if it % 20 == 0 or it == args.iters - 1:
            row = [it, lv, per[:s["fresh"]].mean().item(), ink_err, sched.get_last_lr()[0], round(time.time() - t0, 1)]
            csv.writer(log).writerow(row)
            log.flush()
            if it % 100 == 0:
                print(f"it {it:5d}  loss {lv:.5f}  fresh {row[2]:.5f}  ink err {ink_err:.1e}  lr {row[4]:.1e}  "
                      f"skipped {skipped}  median age {float(pool_ticks.median()):.0f} ticks  {row[5]:.0f}s", flush=True)
        if (it + 1) % args.save_every == 0 or it + 1 in (args.iters, args.stop_after):
            save(it + 1)
            if it + 1 == args.stop_after:
                print(f"stopped; carry on with --resume {out}/state.pt", flush=True)
                break
    log.close()


if __name__ == "__main__":
    main()
