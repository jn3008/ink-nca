"""The ink cellular automaton.

Each site holds some ink (>= 0) and a few memory channels. Every tick, every site looks at its 3x3
neighbourhood and outputs a change to its memory and 9 scores: keep its ink, or send it to one of its
8 neighbours. A softmax over the scores splits the site's ink, so ink is only ever moved, never made
or destroyed.

The network has no biases, so a blank neighbourhood (no ink, no memory) gives exactly zero output:
empty paper stays empty.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Direction 0 keeps the ink; 1-8 send it to a neighbour (dy, dx).
DIRS = [(0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Fixed perception filters, applied to every input channel separately (as in Growing NCA):
# identity, Sobel x, Sobel y and a Laplacian.
FILTERS = torch.tensor([
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    [[1, 2, 1], [2, -12, 2], [1, 2, 1]],
], dtype=torch.float32) / torch.tensor([1.0, 8.0, 8.0, 16.0]).view(4, 1, 1)

_on_grid = {}


def on_grid(h, w, device):
    """(1, 9, H, W) mask: True where direction d from a site stays on the grid."""
    key = (h, w, str(device))
    if key not in _on_grid:
        ys = torch.arange(h, device=device).view(h, 1)
        xs = torch.arange(w, device=device).view(1, w)
        _on_grid[key] = torch.stack([((ys + dy >= 0) & (ys + dy < h) & (xs + dx >= 0) & (xs + dx < w)).expand(h, w)
                                     for dy, dx in DIRS])[None]
    return _on_grid[key]


def shift(x, dy, dx):
    """Move the content of x by (dy, dx), filling with zeros."""
    if dy == 0 and dx == 0:
        return x
    h, w = x.shape[-2:]
    return F.pad(x, (1, 1, 1, 1))[..., 1 - dy:1 - dy + h, 1 - dx:1 - dx + w]


class InkNCA(nn.Module):
    def __init__(self, hidden=16, width=256, hclip=4.0):
        super().__init__()
        self.hidden = hidden
        self.hclip = hclip  # memory is clipped to [-hclip, hclip]
        self.cin = 2 + hidden  # ink, log1p(ink), memory
        # feature c*4 + m is filter m applied to input channel c
        self.register_buffer("dw_fixed", FILTERS[None].repeat(self.cin, 1, 1, 1).view(self.cin * 4, 1, 3, 3))
        self.fc1 = nn.Conv2d(self.cin * 4, width, 1, bias=False)
        self.fc2 = nn.Conv2d(width, hidden + 9, 1, bias=False)
        nn.init.zeros_(self.fc2.weight)  # start by doing nothing: memory unchanged, ink spread evenly

    def step(self, ink, h, fire=None):
        """One tick. ink (B,1,H,W), memory h (B,C,H,W). `fire` (B,1,H,W) picks the sites that update;
        the others keep their ink and memory."""
        x = torch.cat([ink, torch.log1p(ink), h], 1)
        p = F.conv2d(x, self.dw_fixed, padding=1, groups=self.cin)
        out = self.fc2(F.relu(self.fc1(p)))
        dh, scores = out[:, :self.hidden], out[:, self.hidden:]
        scores = scores.masked_fill(~on_grid(*ink.shape[-2:], ink.device), float("-inf"))
        fracs = torch.softmax(scores, 1)
        if fire is not None:
            keep = torch.zeros_like(fracs)
            keep[:, 0] = 1.0
            fracs = torch.where(fire, fracs, keep)
            dh = dh * fire
        sent = ink * fracs  # every transfer is computed from the old grid, so they all arrive together
        new_ink = sum(shift(sent[:, d:d + 1], dy, dx) for d, (dy, dx) in enumerate(DIRS))
        return new_ink, (h + dh).clamp(-self.hclip, self.hclip)

    def blank_memory(self, ink):
        b, _, hh, ww = ink.shape
        return torch.zeros(b, self.hidden, hh, ww, device=ink.device, dtype=ink.dtype)


def fire_masks(gen, shape, rate, device):
    """Which sites update this tick (each with probability `rate`); None means all of them."""
    if rate >= 1.0:
        return None
    return torch.rand(shape, generator=gen, device=device) < rate


def load(path, device="cpu"):
    """A trained model and its checkpoint dict."""
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    model = InkNCA(c["hidden"], c["width"], c.get("hclip", 4.0)).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck
