"""Test a trained rule.

    python evaluate.py runs/honeybee_32_1.0/model.pt                 # everything, into results_honeybee_32_1.0/
    python evaluate.py runs/honeybee_32_1.0/model.pt --only two pairs

Tests (each adds its numbers to summary.json and writes its figures):
  training  the training loss, and every saved checkpoint scored on unseen deposits
  detail    sharpness and drift over 3000 ticks, and the hold test: swap a formed image for the exact
            target (memory kept) and see whether the rule keeps it sharp
  budget    one deposit holding 0.4-1.3x the target's ink: does the image fade (or darken) to match?
  two       two half deposits at separations of 12-96 sites, next to each one alone: when do they
            first affect each other, and do they merge?
  pairs     two half deposits in a few layouts on 72x160 and 128x256 grids, run to tick 3000
  repair    a finished image dragged 1-12 times, or pushed into a blob with memory kept or wiped
  leash     how much memory is left on paper far from any ink
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from inknca.damage import collapse, drag
from inknca.data import KINDS, blob, center_of_mass, place_target
from inknca.model import fire_masks, load
from inknca.viz import Detector, compose, render_ink, render_signed, save_animation

COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": "#b5b4ad",
    "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "font.size": 10, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titlecolor": "#0b0b0b",
})


def frame_times(ticks):
    """Animation frames: every 2nd tick up to 300, then every 20th."""
    return sorted(set(range(0, min(ticks, 300) + 1, 2)) | set(range(300, ticks + 1, 20)))


@torch.no_grad()
def simulate(model, ink, ticks, seed, fire, each=None, frames_at=(), h=None):
    """Run a batch. Every grid in the batch gets the same firing pattern, so runs can be compared
    site by site. each(t, ink, h) is called at every tick; returns the final ink, memory and the
    frames asked for."""
    dev = ink.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    h = model.blank_memory(ink) if h is None else h
    frames_at, frames = set(frames_at), {}
    if 0 in frames_at:
        frames[0] = ink.half().cpu()
    if each:
        each(0, ink, h)
    for t in range(1, ticks + 1):
        ink, h = model.step(ink, h, fire_masks(gen, (1, 1, *ink.shape[-2:]), fire, dev))
        if each:
            each(t, ink, h)
        if t in frames_at:
            frames[t] = ink.half().cpu()
    return ink, h, frames


def mse(a, b):
    return ((a - b) ** 2).mean((1, 2, 3))


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- training

def test_training(model, c, out):
    """Training loss, and every checkpoint of the run scored on four unseen deposits."""
    H = W = 80
    rng = np.random.default_rng(99)
    inks, tgts = [], []
    for k in ["blob", "scribble", "blob", "scribble"]:
        d = torch.as_tensor(KINDS[k](H, W, 40 + rng.uniform(-6, 6), 40 + rng.uniform(-6, 6), rng, c["budget"]),
                            dtype=torch.float32)
        inks.append(d)
        tgts.append(place_target(c["target"], H, W, *center_of_mass(d)))
    ink, tgt = torch.stack(inks)[:, None].to(c["dev"]), torch.stack(tgts)[:, None].to(c["dev"])
    run = os.path.dirname(c["ckpt"])
    probe = [96, 500, 2000]
    res = []
    for path in sorted(glob.glob(os.path.join(run, "ckpt_*.pt"))):
        m, ck = load(path, c["dev"])
        err, ink_err = {}, [0.0]

        def each(t, x, h):
            if t in probe:
                err[t] = float(mse(x, tgt).mean())
            ink_err[0] = max(ink_err[0], float((x.cpu().double().sum((1, 2, 3)) - c["budget"]).abs().max() / c["budget"]))

        simulate(m, ink, max(probe), 7, c["fire"], each)
        res.append(dict(iter=ck["iter"], **{f"mse_t{t}": err[t] for t in probe}, max_rel_ink_drift=ink_err[0]))
        print(f"  checkpoint {ck['iter']}: " + ", ".join(f"t{t} {err[t]:.5f}" for t in probe), flush=True)

    log = list(csv.DictReader(open(os.path.join(run, "train_log.csv"))))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    its = [int(r["iter"]) for r in log]
    ax[0].semilogy(its, [float(r["loss"]) for r in log], color=COLOURS[0], lw=1, label="batch")
    ax[0].semilogy(its, [float(r["fresh_loss"]) for r in log], color=COLOURS[1], lw=1, alpha=0.7, label="fresh deposits")
    ax[0].set(title="Training loss", xlabel="iteration")
    ax[0].legend()
    for j, t in enumerate(probe):
        ax[1].semilogy([r["iter"] for r in res], [r[f"mse_t{t}"] for r in res], "o-", color=COLOURS[j], ms=5,
                       label=f"tick {t}")
    ax[1].set(title="Checkpoints on unseen deposits (error vs target)", xlabel="iteration")
    ax[1].legend()
    save_fig(fig, os.path.join(out, "training.png"))
    return res


# ---------------------------------------------------------------- detail

def test_detail(model, c, out):
    """Sharpness = the ink's total difference between neighbours / the target's (1: as crisp as the target).
    Drift = how far the centre of mass moved. Hold test: at tick 300, swap the ink for the exact target at
    the ink's centre of mass, keep the memory, and run on. A rule that rests on a blurry image smears it
    back within ~20 ticks."""
    dev, target = c["dev"], c["target"]
    H = W = 96
    n = 8

    def edges(a):
        return (a[..., 1:, :] - a[..., :-1, :]).abs().sum((1, 2, 3)) + (a[..., :, 1:] - a[..., :, :-1]).abs().sum((1, 2, 3))

    def placed(x):
        return torch.stack([place_target(target, H, W, *center_of_mass(x[i, 0].cpu())) for i in range(x.shape[0])])[:, None].to(dev)

    x = torch.stack([torch.as_tensor(blob(H, W, 48, 48, np.random.default_rng(700 + i), c["budget"]), dtype=torch.float32)
                     for i in range(n)])[:, None].to(dev)
    c0 = torch.tensor([center_of_mass(x[i, 0].cpu()) for i in range(n)])
    probe = [100, 300, 1000, 3000]
    res, snaps = {}, {}

    def each(t, xx, h):
        if t in probe:
            T = placed(xx)
            cm = torch.tensor([center_of_mass(xx[i, 0].cpu()) for i in range(n)])
            res[t] = dict(sharpness=float((edges(xx) / edges(T)).mean()), mse_recentred=float(mse(xx, T).mean()),
                          drift=float((cm - c0).norm(dim=1).mean()),
                          drift_dy=float((cm - c0)[:, 0].mean()), drift_dx=float((cm - c0)[:, 1].mean()))
            snaps[t] = (xx[0, 0].cpu().numpy(), T[0, 0].cpu().numpy())
        if t == 300:
            snaps["h300"] = (xx.clone(), h.clone())

    simulate(model, x, max(probe), 31, c["fire"], each)
    for t in probe:
        r = res[t]
        print(f"  t={t:5d}: sharpness {r['sharpness']:.2f}, error vs target {r['mse_recentred']:.5f}, "
              f"drift {r['drift']:.2f} sites (mean dy {r['drift_dy']:+.2f}, dx {r['drift_dx']:+.2f})")

    xx, h = snaps["h300"]
    T = placed(xx)
    hold = {}

    def each_hold(t, xi, hi):
        if t in (0, 1, 5, 20, 100, 300):
            hold[t] = dict(sharpness=float((edges(xi) / edges(T)).mean()), mse=float(mse(xi, T).mean()))

    held, _, _ = simulate(model, T.clone(), 300, 32, c["fire"], each_hold, h=h)
    print("  hold test: " + ", ".join(f"t+{t} sharpness {v['sharpness']:.2f}" for t, v in hold.items()))
    tiles = ([("target", render_ink(snaps[300][1]))] + [(f"tick {t}", render_ink(snaps[t][0])) for t in probe]
             + [("hold test, +300", render_ink(held[0, 0].cpu().numpy()))])
    compose(tiles, cols=len(tiles), scale=3, title="Target and output (one run)").save(os.path.join(out, "detail.png"))
    return dict(over_time=res, hold=hold)


# ---------------------------------------------------------------- budget

def test_budget(model, c, out):
    """One deposit holding a share of the budget. It should give a copy at that strength (faded below 1,
    darker above), centred on the deposit."""
    dev, det = c["dev"], c["det"]
    H = W = 96
    fracs = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3]
    kinds = ["blob", "stroke"]
    cases, inks, tgts = [], [], []
    for k in kinds:
        for f in fracs:
            g = torch.as_tensor(KINDS[k](H, W, 48, 48, np.random.default_rng(600), c["budget"] * f), dtype=torch.float32)
            cases.append(dict(kind=k, frac=f))
            inks.append(g)
            tgts.append(place_target(c["target"], H, W, *center_of_mass(g)) * f)
    x, tg = torch.stack(inks)[:, None].to(dev), torch.stack(tgts)[:, None].to(dev)
    probe = (500, 3000)
    res = {}

    def each(t, xx, h):
        if t in probe:
            e = (mse(xx, tg) / torch.tensor([cs["frac"] for cs in cases], device=dev) ** 2).cpu().numpy()
            res[t] = (e, det.peaks(xx), xx.cpu().numpy())

    simulate(model, x, max(probe), 21, c["fire"], each)
    for i, cs in enumerate(cases):
        for t in probe:
            e, pk, _ = res[t]
            best = max(pk[i], key=lambda q: q["cos"], default=None)
            cs[f"rel_mse_t{t}"] = float(e[i])
            cs[f"amp_t{t}"] = best["amp"] if best else 0.0
            cs[f"cos_t{t}"] = best["cos"] if best else 0.0
        print(f"  {cs['kind']:7s} {cs['frac']:.2f}x: strength {cs['amp_t3000']:.2f} (want {cs['frac']:.2f}), "
              f"shape {cs['cos_t3000']:.2f}, relative error {cs['rel_mse_t3000']:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for j, k in enumerate(kinds):
        cc = [cs for cs in cases if cs["kind"] == k]
        ax[0].plot(fracs, [cs["amp_t3000"] for cs in cc], "o-", color=COLOURS[j], ms=6, label=k)
        ax[1].plot(fracs, [cs["cos_t3000"] for cs in cc], "o-", color=COLOURS[j], ms=6, label=k)
    ax[0].plot(fracs, fracs, color="#8a8980", lw=1, ls="--", label="ideal")
    ax[0].set(title="Image strength at tick 3000", xlabel="ink, x full budget", ylabel="strength")
    ax[1].set(title="Shape at tick 3000", xlabel="ink, x full budget", ylabel="cosine", ylim=(0, 1.02))
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    save_fig(fig, os.path.join(out, "budget.png"))
    compose([(f"{cs['kind']} {cs['frac']:.2f}x", render_ink(res[3000][2][i, 0])) for i, cs in enumerate(cases)],
            cols=9, scale=2, title="Budget sweep, tick 3000").save(os.path.join(out, "budget_final.png"))
    return cases


# ---------------------------------------------------------------- two deposits

def test_two(model, c, out):
    """Two half-budget blobs A and B at each separation, run together and alone, plus a full blob at the
    midpoint. With the same firing pattern, together - (A alone + B alone) is exactly zero until the two
    first reach each other."""
    dev, budget, det = c["dev"], c["budget"], c["det"]
    seps = [12, 16, 20, 24, 32, 40, 48, 64, 80, 96]
    H, W = 72, max(seps) + 80
    cy, mid = H / 2, W / 2
    batch, meta = [], []
    for s in seps:
        a = torch.as_tensor(blob(H, W, cy, mid - s / 2, np.random.default_rng(21), budget / 2), dtype=torch.float32)
        b = torch.as_tensor(blob(H, W, cy, mid + s / 2, np.random.default_rng(22), budget / 2), dtype=torch.float32)
        f = torch.as_tensor(blob(H, W, cy, mid, np.random.default_rng(21), budget), dtype=torch.float32)
        batch += [a, b, a + b, f]
        meta.append(dict(sep=s, A=center_of_mass(a), B=center_of_mass(b), M=center_of_mass(a + b)))
    ink = torch.stack(batch)[:, None].to(dev)
    S, ticks = len(seps), 3000
    times = frame_times(ticks)
    ink_diff, mem_diff = np.zeros((ticks + 1, S)), np.zeros((ticks + 1, S))
    trace = {k: np.zeros((ticks + 1, S)) for k in ("amp_A", "amp_B", "amp_M", "cos_A", "cos_B", "cos_M")}
    mem_maps = {}

    def near(amp, cos, b, pos, r=4):  # strongest copy within r sites of pos
        oy, ox = int(round(pos[0] - det.tcy)), int(round(pos[1] - det.tcx))
        a = amp[b, 0, max(oy - r, 0):oy + r + 1, max(ox - r, 0):ox + r + 1]
        cs = cos[b, 0, max(oy - r, 0):oy + r + 1, max(ox - r, 0):ox + r + 1]
        j = int(a.argmax())
        return float(a.flatten()[j]), float(cs.flatten()[j])

    def each(t, x, h):
        ink_diff[t] = ((x[2::4] - x[0::4] - x[1::4]).abs().sum((1, 2, 3)) / budget).cpu().numpy()
        hd = h[2::4] - h[0::4] - h[1::4]
        mem_diff[t] = hd.abs().amax((1, 2, 3)).cpu().numpy()
        if t in times:
            mem_maps[t] = hd.norm(dim=1).half().cpu()
        if t % 5 == 0 or t == ticks:
            amp, cos = det.maps(x[2::4])
            for i, m in enumerate(meta):
                for key in ("A", "B", "M"):
                    trace[f"amp_{key}"][t, i], trace[f"cos_{key}"][t, i] = near(amp, cos, i, m[key])

    final, _, frames = simulate(model, ink, ticks, 3, c["fire"], each, times)
    every5 = np.arange(0, ticks + 1, 5)
    for k in trace:
        trace[k] = np.stack([np.interp(np.arange(ticks + 1), every5, trace[k][every5, i]) for i in range(S)], 1)

    found = det.peaks(final)
    summary = []
    for i, m in enumerate(meta):
        p = {name: found[4 * i + j] for j, name in enumerate(["A_alone", "B_alone", "joint", "full_mid"])}
        p["sum_of_controls"] = det.peaks(final[4 * i:4 * i + 1] + final[4 * i + 1:4 * i + 2])[0]
        jp = [q for q in p["joint"] if q["amp"] > 0.25]
        if not jp:
            verdict = "no recognisable image"
        elif len(jp) == 1:
            q = jp[0]
            where = (q["cx"] - m["A"][1]) / max(m["B"][1] - m["A"][1], 1e-9)
            verdict = (f"one {'full' if q['amp'] > 0.75 else 'partial'} image (amp {q['amp']:.2f}) "
                       f"at {where:.2f} of the way from A to B")
        else:
            verdict = f"{len(jp)} images, amps " + ", ".join(f"{q['amp']:.2f}" for q in jp)
        ni, nh = np.nonzero(ink_diff[:, i] > 1e-6)[0], np.nonzero(mem_diff[:, i] > 1e-6)[0]
        summary.append(dict(sep=m["sep"], verdict=verdict, peaks=p,
                            first_ink_interaction_step=int(ni[0]) if len(ni) else None,
                            first_hidden_interaction_step=int(nh[0]) if len(nh) else None,
                            final_ink_diff=float(ink_diff[-1, i]),
                            amp_final=dict(A=trace["amp_A"][-1, i], B=trace["amp_B"][-1, i], M=trace["amp_M"][-1, i])))
        print(f"  sep {m['sep']:3d}: {verdict}; first contact at tick "
              f"{summary[-1]['first_hidden_interaction_step']} (memory) / {summary[-1]['first_ink_interaction_step']} (ink)")

    cols = min(S, 5)
    rows = (S + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), sharey=True, squeeze=False)
    for i, m in enumerate(meta):
        a = axs[i // cols, i % cols]
        for j, (key, label) in enumerate([("A", "at A"), ("B", "at B"), ("M", "at midpoint")]):
            a.plot(trace[f"amp_{key}"][:, i], color=COLOURS[j], lw=1.5, label=label)
        a.axhline(0.5, color="#8a8980", lw=0.8, ls="--")
        a.axhline(1.0, color="#8a8980", lw=0.8, ls=":")
        a.set_title(f"separation {m['sep']}")
        a.set_xscale("symlog", linthresh=100)
        a.set_xlim(left=0)
        if i == 0:
            a.legend(fontsize=8)
    for j in range(S, rows * cols):
        axs[j // cols, j % cols].axis("off")
    fig.supylabel("image strength, run together\n(1 = full copy, 0.5 = half strength)", fontsize=9)
    fig.supxlabel("tick", fontsize=9)
    save_fig(fig, os.path.join(out, "two_amplitudes.png"))

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, m in enumerate(meta):
        ax[0].semilogy(np.maximum(ink_diff[:, i], 1e-10), color=BLUES[int(i * (len(BLUES) - 1) / max(S - 1, 1))],
                       lw=1.2, label=f"sep {m['sep']}")
    ax[0].set(title="Together - (A alone + B alone), ink / budget", xlabel="tick", xscale="symlog")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].plot(seps, [s["first_hidden_interaction_step"] or np.nan for s in summary], "o-", color=COLOURS[0], ms=6,
               label="memory first differs")
    ax[1].plot(seps, [s["first_ink_interaction_step"] or np.nan for s in summary], "s-", color=COLOURS[1], ms=6,
               label="ink first differs")
    ax[1].set(title="When do the two blobs first meet?", xlabel="separation (sites)", ylabel="tick")
    ax[1].legend()
    save_fig(fig, os.path.join(out, "two_interaction.png"))

    fin = final.cpu().numpy()
    panels = []
    for i, m in enumerate(meta):
        panels += [(f"sep {m['sep']}: A alone + B alone", render_ink(fin[4 * i, 0] + fin[4 * i + 1, 0])),
                   (f"sep {m['sep']}: together", render_ink(fin[4 * i + 2, 0])),
                   (f"sep {m['sep']}: full blob at the midpoint", render_ink(fin[4 * i + 3, 0]))]
    compose(panels, cols=3, scale=2, title=f"Two half-budget blobs, tick {ticks}").save(os.path.join(out, "two_final.png"))

    for i, m in enumerate(meta):
        anim = []
        for t in times:
            a, b, ab = (frames[t][4 * i + j, 0].float().numpy() for j in range(3))
            anim.append(compose([
                ("A alone", render_ink(a)), ("B alone", render_ink(b)), ("A alone + B alone", render_ink(a + b)),
                ("together", render_ink(ab)), ("|together - (A + B)|, ink", render_signed(ab - a - b, 0.25)),
                ("|together - (A + B)|, memory", render_signed(mem_maps[t][i].float().numpy(), 1.0))],
                cols=3, scale=2, title=f"Two half-budget blobs, separation {m['sep']}   tick {t}"))
        save_animation(anim, os.path.join(out, f"two_sep{m['sep']:03d}"))
    return dict(grid=[H, W], runs=summary)


# ---------------------------------------------------------------- pairs

def test_pairs(model, c, out):
    """Two half deposits, one higher than the other, level, or close (30 apart). Far apart they should
    give two faded images that stay put; close, one full image. On a 72x160 grid and, with the same
    layout in the middle, a 128x256 grid (to check the borders don't matter)."""
    dev, budget, det = c["dev"], c["budget"], c["det"]
    layouts = {"left high": [(22, 40), (36, 120)], "left low": [(50, 40), (36, 120)], "level": [(36, 40), (36, 120)],
               "right high": [(36, 40), (22, 120)], "close (30)": [(36, 65), (36, 95)]}
    res, tiles = [], []
    for H, W in [(72, 160), (128, 256)]:
        oy, ox = (H - 72) // 2, (W - 160) // 2
        x = torch.stack([torch.as_tensor(sum(blob(H, W, y + oy, xx + ox, np.random.default_rng(i), budget * 0.5)
                                             for i, (y, xx) in enumerate(spots)), dtype=torch.float32)
                         for spots in layouts.values()])[:, None].to(dev)
        snaps = {}

        def each(t, xx, h):
            if t in (500, 3000):
                snaps[t] = xx.clone()

        simulate(model, x, 3000, 41, c["fire"], each)
        for i, name in enumerate(layouts):
            pk = [p for p in det.peaks(snaps[3000][i:i + 1])[0] if p["cos"] > 0.8]
            moved = float((snaps[3000][i] - snaps[500][i]).abs().sum() / budget)
            r = dict(grid=f"{H}x{W}", layout=name, images=len(pk), amps=[round(p["amp"], 2) for p in pk],
                     change_500_3000=moved)
            res.append(r)
            print(f"  {H}x{W} {name:11s}: {len(pk)} image(s), strengths {r['amps']}, "
                  f"ink moved between ticks 500 and 3000: {moved:.2f} of the budget")
            if H == 72:
                tiles.append((f"{name}, tick 3000", render_ink(snaps[3000][i, 0].cpu().numpy())))
    compose(tiles, cols=1, scale=3, title="Two half deposits, 72x160").save(os.path.join(out, "pairs.png"))
    return res


# ---------------------------------------------------------------- repair

def test_repair(model, c, out):
    """A finished image (tick 1000), then dragged 1-12 times like the demo's smudge tool, or pushed into
    one blob with its memory kept or wiped. Error against the target over the next 1500 ticks."""
    dev, target = c["dev"], c["target"]
    H = W = 80
    d = torch.as_tensor(blob(H, W, 40, 40, np.random.default_rng(77), c["budget"]), dtype=torch.float32)
    tgt0 = place_target(target, H, W, *center_of_mass(d)).to(dev)
    ink, h, _ = simulate(model, d[None, None].to(dev), 1000, 5, c["fire"])
    rng = np.random.default_rng(123)
    names, inks, hs, tgts = [], [], [], []
    for name, n in [("none", 0), ("1 drag", 1), ("3 drags", 3), ("6 drags", 6), ("12 drags", 12)]:
        x = ink[0, 0].clone()
        for _ in range(n):
            x = drag(x, None, rng, "keep")[0]
        names.append(name); inks.append(x); hs.append(h[0].clone()); tgts.append(tgt0)
    for name, wipe in [("pushed into blob", False), ("pushed into blob + forget", True)]:
        x = collapse(ink[0, 0], np.random.default_rng(5), max_offset=0, kinds={"blob": blob})
        names.append(name); inks.append(x)
        hs.append(torch.zeros_like(h[0]) if wipe else h[0].clone())
        tgts.append(place_target(target, H, W, *center_of_mass(x.cpu())).to(dev))
    tg = torch.stack(tgts)[:, None]
    ticks = 1500
    err = np.zeros((ticks + 1, len(names)))

    def each(t, x, hh):
        err[t] = mse(x, tg).cpu().numpy()

    times = frame_times(ticks)
    _, _, frames = simulate(model, torch.stack(inks)[:, None], ticks, 9, c["fire"], each, times, h=torch.stack(hs))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, name in enumerate(names):
        ax.semilogy(err[:, i], color=COLOURS[i], lw=1.5, label=name)
    ax.set(title="Repair after damage to a finished image", xlabel="ticks after damage", ylabel="error vs target")
    ax.legend(fontsize=8)
    save_fig(fig, os.path.join(out, "repair_curves.png"))
    anim = [compose([(name, render_ink(frames[t][i, 0].float().numpy())) for i, name in enumerate(names)], cols=4,
                    scale=2, title=f"Repair after damage   tick {t}") for t in times]
    save_animation(anim, os.path.join(out, "repair"))
    anim[0].save(os.path.join(out, "repair_start.png"))
    anim[-1].save(os.path.join(out, "repair_final.png"))
    res = {name: dict(after=float(err[0, i]), t100=float(err[100, i]), t500=float(err[500, i]), final=float(err[-1, i]))
           for i, name in enumerate(names)}
    for name, r in res.items():
        print(f"  {name:28s} {r['after']:.4f} -> t100 {r['t100']:.4f} -> t1500 {r['final']:.4f}")
    return res


# ---------------------------------------------------------------- leash

def test_leash(model, c, out):
    """One full deposit on a 160x160 grid. At ticks 300, 1000 and 3000: the share of sites more than 8 sites
    from any ink (> 1e-3) that still hold memory (largest |h| over the channels > 0.05)."""
    H = W = 160
    x = torch.as_tensor(blob(H, W, 80, 80, np.random.default_rng(3), c["budget"]), dtype=torch.float32)[None, None].to(c["dev"])
    res = {}

    def each(t, xx, h):
        if t in (300, 1000, 3000):
            far = (1 - F.max_pool2d((xx > 1e-3).float(), 17, stride=1, padding=8))[0, 0] > 0
            hm = h.abs().amax(1)[0]
            res[t] = dict(far_sites=int(far.sum()), share_with_memory=float((hm[far] > 0.05).float().mean()),
                          max_far_memory=float(hm[far].max()) if far.any() else 0.0)

    simulate(model, x, 3000, 42, c["fire"], each)
    for t, r in res.items():
        print(f"  t={t:5d}: {100 * r['share_with_memory']:.1f}% of sites more than 8 from any ink hold memory "
              f"above 0.05 (largest there {r['max_far_memory']:.2f})")
    return res


TESTS = {"training": test_training, "detail": test_detail, "budget": test_budget, "two": test_two,
         "pairs": test_pairs, "repair": test_repair, "leash": test_leash}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="a model.pt")
    ap.add_argument("--out", help="default: results_<run name>/")
    ap.add_argument("--only", nargs="+", choices=TESTS, default=list(TESTS))
    args = ap.parse_args()
    out = args.out or "results_" + os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load(args.ckpt, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    target = ck["target_img"].cpu().numpy()
    c = dict(ckpt=args.ckpt, dev=dev, target=target, budget=float(target.sum()), det=Detector(target, dev),
             fire=ck["fire"])
    path = os.path.join(out, "summary.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    results["checkpoint"] = dict(path=args.ckpt, iter=ck["iter"], fire=c["fire"], budget=c["budget"])
    for name in args.only:
        print(f"== {name}", flush=True)
        results[name] = TESTS[name](model, c, out)
        json.dump(results, open(path, "w"), indent=1, default=float)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
