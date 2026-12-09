"""Drawing ink as images, panels and animations, and finding copies of the target in a grid."""
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .data import center_of_mass


def render_ink(ink):
    """Ink as 8-bit grey: paper white, ink black (anything above 1 is just black)."""
    return (255 * (1 - np.clip(np.asarray(ink, dtype=np.float32), 0, 1))).astype(np.uint8)


def render_signed(x, scale):
    """Size of x as a heat map: white at 0, dark red at `scale` and above."""
    a = np.clip(np.abs(np.asarray(x, dtype=np.float32)) / scale, 0, 1)
    return (255 * np.stack([1 - 0.35 * a, 1 - a, 1 - a], -1)).astype(np.uint8)


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def compose(panels, cols, scale=3, pad=6, title=None):
    """A grid of labelled images: panels is a list of (label, uint8 array)."""
    font = _font(13)
    imgs = []
    for label, a in panels:
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        imgs.append((label, Image.fromarray(a).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST)))
    pw, ph = max(im.width for _, im in imgs), max(im.height for _, im in imgs)
    rows = (len(imgs) + cols - 1) // cols
    top, cell_h = (22 if title else 0), ph + 18
    canvas = Image.new("RGB", (cols * (pw + pad) + pad, top + rows * (cell_h + pad) + pad), (235, 235, 235))
    d = ImageDraw.Draw(canvas)
    if title:
        d.text((pad, 4), title, fill=(20, 20, 20), font=_font(14))
    for k, (label, im) in enumerate(imgs):
        r, c = divmod(k, cols)
        x, y = pad + c * (pw + pad), top + pad + r * (cell_h + pad)
        d.text((x, y), label, fill=(30, 30, 30), font=font)
        canvas.paste(im, (x, y + 18))
        d.rectangle([x - 1, y + 17, x + im.width, y + 18 + im.height], outline=(150, 150, 150))
    return canvas


def save_animation(frames, stem, fps=20):
    """Write PIL frames to <stem>.gif, and to <stem>.mp4 too if ffmpeg is installed."""
    frames[0].save(stem + ".gif", save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)
    if not shutil.which("ffmpeg"):
        return
    w, h = frames[0].size
    w2, h2 = w + w % 2, h + h % 2  # the encoder wants even sizes
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w2}x{h2}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
                          "-vcodec", "libx264", "-crf", "20", stem + ".mp4"], stdin=subprocess.PIPE)
    for f in frames:
        if f.size != (w2, h2):
            g = Image.new("RGB", (w2, h2), (235, 235, 235))
            g.paste(f, (0, 0))
            f = g
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


class Detector:
    """Finds copies of the target in an ink grid by sliding it over every position.

    amplitude = <window, target> / <target, target>: about 1 for a full copy, 0.5 for a half-strength one.
    cosine = <window, target> / (|window| |target|): about 1 when the window has the target's shape,
    however faint.
    """

    def __init__(self, target, device):
        self.T = torch.as_tensor(target, dtype=torch.float32, device=device)[None, None]
        self.tt = float((self.T ** 2).sum())
        self.ones = torch.ones_like(self.T)
        self.tcy, self.tcx = center_of_mass(target)

    @torch.no_grad()
    def maps(self, ink):
        """Amplitude and cosine for every top-left offset of the target. ink: (B,1,H,W)."""
        ink = ink.float()
        dot = F.conv2d(ink, self.T)
        win = F.conv2d(ink ** 2, self.ones).clamp_min(1e-12).sqrt()
        return dot / self.tt, dot / (win * self.tt ** 0.5)

    @torch.no_grad()
    def peaks(self, ink, min_amp=0.15, min_cos=0.5, nms=21):
        """The copies found in each grid: lists of {cy, cx, amp, cos}, strongest first, positioned by the
        copy's centre of mass."""
        amp, cos = self.maps(ink)
        score = amp * (cos > min_cos)
        top = F.max_pool2d(score, nms, stride=1, padding=nms // 2)
        out = []
        for b in range(ink.shape[0]):
            found = [dict(cy=oy + self.tcy, cx=ox + self.tcx, amp=float(amp[b, 0, oy, ox]), cos=float(cos[b, 0, oy, ox]))
                     for oy, ox in torch.nonzero((score[b, 0] == top[b, 0]) & (score[b, 0] > min_amp)).tolist()]
            out.append(sorted(found, key=lambda p: -p["amp"]))
        return out
