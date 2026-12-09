# Ink NCA

A neural cellular automaton that draws an image by moving ink around, never making or destroying any.
Every site of a grid runs the same small network on its 3 × 3 neighbourhood and decides how to split
its ink between itself and its 8 neighbours. Trained on a target image, the rule turns any deposit of
ink into that image, at a strength set by how much ink the deposit holds.

Inspired by Mordvintsev et al., [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/).

## The rule

- **State:** each site holds some ink (≥ 0) and 16 memory channels (14 in recipe 1.1), all zero at the start.
- **Network:** fixed perception filters (identity, Sobel x and y, Laplacian) on ink, `log1p(ink)` and
  memory, then a 256-wide hidden layer, with no biases. Outputs: a change to the memory (clipped to ±4)
  and 9 scores: keep the ink, or send it to one of the 8 neighbours.
- **Moving ink:** a softmax over the scores (off-grid directions masked out) splits each site's ink.
  Every transfer is computed from the old grid and they all arrive together, so ink is conserved exactly.
- **Updates:** each site updates on a given tick with probability 0.5.
- **What it sees:** only its own neighbourhood. Never the target, its position or the amount of ink.
  With no biases, a blank neighbourhood gives exactly zero output, so empty paper stays empty.

## Training

`train.py` keeps a pool of samples, as in Growing NCA, so images live on across iterations. Each
iteration takes 32 samples, replaces the worst with fresh deposits, disturbs a few finished ones,
runs the rule for 64–160 ticks and scores it against the target placed on the ink.

- **Starts:** single deposits of nine kinds (blobs, scribbles, pen strokes, polygons, clouds, …) holding
  0.25–1.3× the target's ink, with the target faded or darkened to match. Half the starts split the ink
  over 2–3 deposits at most 36 sites apart, scored against one image. A quarter of those are instead
  two deposits at least 48 apart, scored against two faded images. Nothing in between is trained.
- **Disturbances:** drags, smudges, stirring, blurring into fuzz, scattering, or pushing everything into
  one blob, with the memory moved, left in place or wiped.
- **Loss:** squared error weighted towards the target's edges, an edge term and a multi-scale
  (Laplacian pyramid) term, scored at four ticks, plus penalties for a finished image drifting and for
  memory far from any ink.
- **Curriculum:** split starts, disturbances and faded targets ramp in over the first 40% of the run;
  rollouts get longer after 65%.

6000 iterations take about 95 minutes on an RTX 4090. Recipes **1.0** and **1.1** differ only in the
number of memory channels: 16 and 14.

## Results

From `evaluate.py`, on the four models in `runs/`:

| | bee 1.0 | bee 1.1 | lizard 1.0 (40 × 40) | lizard 1.1 (32 × 32) |
|---|---|---|---|---|
| sharpness at tick 300 / 3000 (1 = as crisp as the target) | 0.93 / 0.94 | 0.95 / 0.94 | 0.87 / 0.89 | 0.88 / 0.91 |
| hold test (sharpness after 300 ticks) | 0.93 | 0.94 | 0.89 | 0.92 |
| drift by tick 3000 (sites) | 0.5 | 0.8 | 1.1 | 0.4 |
| strength from 0.4× / 1× / 1.3× the ink | 0.38 / 0.97 / 1.24 | 0.39 / 0.97 / 1.26 | 0.37 / 0.96 / 1.18 | 0.37 / 0.97 / 1.21 |
| two half deposits merge up to (sites apart) | 40 | 40 | 32 | 40 |
| strength of the two faded images (48+ apart) | 0.48–0.49 | 0.49–0.50 | 0.48 | 0.45–0.49 |
| far sites still holding memory at tick 3000 | 7% | 11% | 13% | 2% |

`runs/honeybee_32_1.0_seed1` is bee 1.0 trained again with `--seed 1` (the 16-channel bee in the web app). It
merges up to 32 sites apart instead of 40, so where the switch from merging to staying apart falls varies
between runs.

Pushed into a single blob, every model draws the image again: the error falls from 0.05–0.18 to under
0.005 within 1500 ticks. Drags are repaired less well. Bee 1.0 undoes a single drag; the others only
partly. After 12 drags, no model fully restores the image.

## Usage

```sh
pip install -r requirements.txt

python train.py --target targets/honeybee_32.png                     # recipe 1.0, into runs/honeybee_32_1.0/
python train.py --recipe 1.1 --target targets/lizard_32.png
python train.py --resume runs/honeybee_32_1.0/state.pt               # carry on after a stop

python verify.py runs/honeybee_32_1.0/model.pt                       # ink conserved, moves only to neighbours
python evaluate.py runs/honeybee_32_1.0/model.pt                     # into results_honeybee_32_1.0/

python render_sim.py --model "bee 1.0" --type far --sep 60 --size 72x160 --ticks 3000
python compose_figure.py a.png b.png --captions "tick 0" "tick 3000" --out figure
python export_weights.py add runs/honeybee_32_1.0/model.pt --name "bee 1.0"
```

## Web app

`web/` runs the rule in the browser (React and TensorFlow.js, built with Vite): draw some ink, release
it, then smudge or pull the image around.

```sh
cd web && npm install
npm run dev                                  # work on it
npm run build                                # the embeddable page, in web/dist/
python3 record/record_server.py              # record it frame by frame: http://localhost:8766/record/
```

`web/models/` holds the exported models, and `web/models.js` picks which go into the build (comment a line
out to leave a model out). `dist/` is self-contained: copy it to a site and embed it with
`<iframe src="dist/?model=bee">`. The URL options are listed in `web/index.html`.

## Files

| | |
|---|---|
| `inknca/model.py` | the rule |
| `inknca/data.py` | target loading and the deposit kinds |
| `inknca/damage.py` | the disturbances |
| `inknca/viz.py` | drawing panels and animations; finding copies of the target in a grid |
| `train.py` | training (recipes 1.0 and 1.1) |
| `verify.py` | checks that ink is conserved and only moves to neighbours |
| `evaluate.py` | the tests behind the results above |
| `render_sim.py`, `compose_figure.py` | frames and figures |
| `export_weights.py` | models for the web app |
| `web/` | the web app, and a recorder for making videos of it |
| `targets/` | the honeybee and the lizard |
| `runs/` | the final models, with their settings and training logs |
