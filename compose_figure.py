"""Put images side by side with a caption under each, saved as PNG and SVG (for figures in the writeup).

    python compose_figure.py a.png b.png c.png --captions "tick 0" "tick 300" "tick 3000" --out writeup/figures/forming
    python compose_figure.py a.png b.png --captions "Before" "After a long drag, memory moved with the ink" \
        --stroke "#888" --stroke-width 1 --gap 24 --caption-gap 8 --font Helvetica --font-size 14 --wrap 0.9

Writes <out>.png and <out>.svg. All sizes are in pixels of the output image (the PNG can be rendered larger
with --png-scale). Images keep their own size unless --height is given; they're scaled with nearest-neighbour
so pixel art stays crisp. The border is drawn outside each image, so it never covers any of it. Captions are
centred under their image and wrap at --wrap x the image's width; a single word longer than that stays on one line.
The SVG embeds the images, so it is self-contained; its captions are real text in the chosen font family.
"""
import argparse
import base64
import glob
import io
import os
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
             os.path.expanduser("~/Library/Fonts"), "/usr/share/fonts", "C:/Windows/Fonts"]


def find_font(name):
    """A font file path, or a name like 'Helvetica' / 'Arial' looked up in the usual font folders."""
    if os.path.isfile(name):
        return name
    want = name.lower().replace(" ", "")
    files = [f for d in FONT_DIRS for f in glob.glob(os.path.join(d, "**", "*.tt[fc]"), recursive=True)
             + glob.glob(os.path.join(d, "**", "*.otf"), recursive=True)]
    for f in files:  # exact file name first ("Arial.ttf"), then a prefix match ("Arial Bold.ttf" for "arialbold")
        if os.path.splitext(os.path.basename(f))[0].lower().replace(" ", "") == want:
            return f
    for f in sorted(files, key=len):
        if os.path.basename(f).lower().replace(" ", "").startswith(want):
            return f
    raise SystemExit(f"--font: no font file found for {name!r}; pass a path to a .ttf/.otf/.ttc file")


def wrap(text, font, width):
    """Greedy word wrap to `width` pixels. Explicit newlines in the caption are kept."""
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = f"{line} {word}".strip()
            if line and font.getlength(trial) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def png_data_uri(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="input images, left to right")
    ap.add_argument("--captions", nargs="+", required=True, help="one caption per image, in the same order")
    ap.add_argument("--out", required=True, help="output path without extension (.png and .svg are added)")
    ap.add_argument("--stroke", default="#000000", help="border colour (any CSS/PIL colour, e.g. '#888' or 'black')")
    ap.add_argument("--stroke-width", type=float, default=1.0, help="border thickness in pixels; 0 for no border")
    ap.add_argument("--gap", type=float, default=16.0, help="space between neighbouring images (border to border)")
    ap.add_argument("--caption-gap", type=float, default=8.0, help="space between an image's border and its caption")
    ap.add_argument("--font", default="Helvetica", help="font name or path to a .ttf/.otf/.ttc file")
    ap.add_argument("--font-size", type=float, default=14.0, help="caption font size in pixels")
    ap.add_argument("--line-height", type=float, default=1.25, help="caption line spacing, as a multiple of the font size")
    ap.add_argument("--wrap", type=float, default=1.0, help="caption line length before wrapping, as a fraction of "
                                                            "the width of its image")
    ap.add_argument("--text-color", default="#000000", help="caption colour")
    ap.add_argument("--height", type=int, default=None, help="scale every image to this height (keeps aspect ratio)")
    ap.add_argument("--margin", type=float, default=8.0, help="empty space around the whole figure")
    ap.add_argument("--background", default="white", help="background colour, or 'none' for transparent")
    ap.add_argument("--png-scale", type=float, default=1.0, help="render the PNG this many times larger (e.g. 2 for "
                                                                 "a sharper print); the SVG is unaffected")
    args = ap.parse_args()
    if len(args.captions) != len(args.images):
        ap.error(f"got {len(args.images)} images but {len(args.captions)} captions; give one caption per image "
                 "(use \"\" for none)")

    # ---- layout, in output (SVG) pixels
    imgs = []
    for p in args.images:
        im = Image.open(p).convert("RGBA")
        if args.height:
            im = im.resize((max(1, round(im.width * args.height / im.height)), args.height), Image.NEAREST)
        imgs.append(im)
    font_path = find_font(args.font)
    font = ImageFont.truetype(font_path, round(args.font_size))
    family = font.getname()[0]
    sw, lh = args.stroke_width, args.font_size * args.line_height
    ascent = font.getmetrics()[0]

    cells, x = [], args.margin
    img_top = args.margin + sw
    row_h = max(im.height for im in imgs)
    for im, cap in zip(imgs, args.captions):
        ix = x + sw
        lines = wrap(cap, font, args.wrap * im.width) if cap else []
        cells.append(dict(im=im, x=ix, y=img_top, lines=lines, cx=ix + im.width / 2))
        x = ix + im.width + sw + args.gap
    width = x - args.gap + args.margin
    cap_top = img_top + row_h + sw + args.caption_gap
    n_lines = max((len(c["lines"]) for c in cells), default=0)
    height = (cap_top + n_lines * lh if n_lines else img_top + row_h + sw) + args.margin

    # ---- SVG
    bg = None if args.background.lower() == "none" else args.background
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" '
           f'viewBox="0 0 {width:g} {height:g}">']
    if bg:
        svg.append(f'<rect width="100%" height="100%" fill="{escape(bg)}"/>')
    for c in cells:
        im = c["im"]
        svg.append(f'<image x="{c["x"]:g}" y="{c["y"]:g}" width="{im.width}" height="{im.height}" '
                   f'image-rendering="optimizeSpeed" style="image-rendering:pixelated" href="{png_data_uri(im)}"/>')
        if sw > 0:  # stroke centred on a rect half a stroke outside the image, so it lies fully outside it
            svg.append(f'<rect x="{c["x"] - sw / 2:g}" y="{c["y"] - sw / 2:g}" width="{im.width + sw:g}" '
                       f'height="{im.height + sw:g}" fill="none" stroke="{escape(args.stroke)}" stroke-width="{sw:g}"/>')
        for i, line in enumerate(c["lines"]):
            svg.append(f'<text x="{c["cx"]:g}" y="{cap_top + ascent + i * lh:g}" text-anchor="middle" '
                       f'font-family="{escape(family)}" font-size="{args.font_size:g}" '
                       f'fill="{escape(args.text_color)}">{escape(line)}</text>')
    svg.append("</svg>")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".svg", "w") as f:
        f.write("\n".join(svg) + "\n")

    # ---- PNG: the same layout drawn at --png-scale
    s = args.png_scale
    canvas = Image.new("RGBA", (round(width * s), round(height * s)), bg or (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    pfont = ImageFont.truetype(font_path, round(args.font_size * s))
    for c in cells:
        im = c["im"]
        if sw > 0:
            draw.rectangle([round((c["x"] - sw) * s), round((c["y"] - sw) * s),
                            round((c["x"] + im.width + sw) * s) - 1, round((c["y"] + im.height + sw) * s) - 1],
                           fill=args.stroke)
            draw.rectangle([round(c["x"] * s), round(c["y"] * s), round((c["x"] + im.width) * s) - 1,
                            round((c["y"] + im.height) * s) - 1], fill=bg or (0, 0, 0, 0))
        big = im.resize((round((c["x"] + im.width) * s) - round(c["x"] * s),
                         round((c["y"] + im.height) * s) - round(c["y"] * s)), Image.NEAREST)
        canvas.alpha_composite(big, (round(c["x"] * s), round(c["y"] * s)))
        for i, line in enumerate(c["lines"]):
            draw.text((c["cx"] * s, (cap_top + ascent + i * lh) * s), line, font=pfont, fill=args.text_color,
                      anchor="ms")
    (canvas if bg is None else canvas.convert("RGB")).save(args.out + ".png")
    print(f"wrote {args.out}.png ({canvas.width}x{canvas.height}) and {args.out}.svg ({width:g}x{height:g}), "
          f"font {family} ({font_path})")


if __name__ == "__main__":
    main()
