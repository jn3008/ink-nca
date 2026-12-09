# Targets

Any picture works: pass it with `--target`. Dark is ink and transparent is paper (a light drawing
on a dark background is detected and inverted). The ink is cropped, scaled to fit the canvas set
by `--target-size` (with a 1-site margin) and centred.

The ink budget is the sum of the target, so a darker or fuller picture needs more ink. Each
checkpoint stores its target, so the other scripts pick it up on their own.

- `honeybee_32.png`: the honeybee, 32 × 32
- `lizard_32.png`, `lizard_40.png`, `lizard_48.png`: the lizard, already processed to 32 × 32, 40 × 40 and
  48 × 48 (8-bit grey).
  Train with the matching `--target-size`.
