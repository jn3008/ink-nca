// The simulation, drawing tools and canvas rendering, outside React. React reads a snapshot of the state
// (subscribe / getSnapshot, for useSyncExternalStore) and calls the methods below; the engine runs its own
// requestAnimationFrame loop and draws straight onto the canvas.
import * as tf from '@tensorflow/tfjs';
import '@tensorflow/tfjs-backend-webgpu';
import { InkNCA, type InkModel, type Weights } from './inknca';

export type Tool = 'draw' | 'smudge' | 'magnet';
type Pt = [number, number];  // [y, x] in sites
type Win = [number, number, number, number];  // [y0, x0, h, w]

/** One line of models/index.json. */
export interface Entry {
  name: string;
  note?: string;
  about?: string;
  file: string;
  source?: string;
}

export interface Settings {
  model: string;
  budget: number;  // ink budget as a multiple of the model's full budget
  brush: number;
  pull: number;
  tool: Tool;
  sep: number;
  grid: string;
  speed: number;  // steps per frame
  fire: number;
  torus: boolean;
  channel: number;  // 0 = ink, k = hidden channel k
}

/** HUD pieces: `pre` plain, `b` bold, `post` plain. */
export interface HudPart { pre?: string; b?: string; post?: string }

export interface Snapshot extends Settings {
  ready: boolean;
  error: string;
  entries: Entry[];
  released: boolean;
  running: boolean;
  H: number;
  W: number;
  C: number;
  backend: string;
  rate: string;
  hud: HudPart[];
  hint: boolean;
}

const POUR = 0.006;  // fraction of the pot poured per animation frame while the pen is down
const EPS = 1e-5;
export const fmt = (x: number, d = 1) =>
  x.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });

async function fetchJSON<T>(url: URL): Promise<T> {
  const r = await fetch(url, { cache: 'no-cache' });  // always check for a newer file
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  return r.json() as Promise<T>;
}

// Starting settings. Each can also be set per embed from the URL (?speed=8 etc., listed in web/index.html).
const DEFAULTS: Settings = {
  model: '',        // '' = the first model in web/models.js
  grid: '72x160',   // height x width in sites
  budget: 1,        // ink budget, as a multiple of the model's full budget
  brush: 2.5,       // brush size
  speed: 2,         // steps per frame
  fire: 0.5,        // firing rate; replaced by the model's own training rate when it loads
  pull: 0.5,        // magnet pull
  sep: 40,          // separation for the two-blob preset
  torus: false,      // wrap edges
  channel: 0,       // what to show: 0 = ink, k = hidden channel k
  tool: 'draw',
};

export class Engine {
  readonly q: URLSearchParams;
  P: Settings;
  entries: Entry[] = [];
  private listURL: URL;
  private loaded = new Map<string, Promise<Weights>>();
  private W8!: Weights;
  private model!: InkModel;
  private C = 16;
  private H = 0;
  private Wd = 0;
  private paint = new Float32Array(0);
  private ink: tf.Tensor4D | null = null;
  private h: tf.Tensor4D | null = null;
  private running = false;
  private released = false;
  private t = 0;
  private drawing = false;
  private last: Pt | null = null;
  private hover: Pt | null = null;
  private status = '';
  private win: Win | null = null;
  private epoch = 0;
  private active: Float32Array | null = null;  // InkNCA.activity from the last frame, to place the window
  private ready = false;
  private error = '';
  private rate = '';
  private hud: HudPart[] = [{ pre: 'loading…' }];
  private hint = false;

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private off = document.createElement('canvas');
  private octx = this.off.getContext('2d')!;

  private listeners = new Set<() => void>();
  private snap!: Snapshot;

  constructor(search: string) {
    this.q = new URLSearchParams(search);
    const q = this.q;
    this.P = { ...DEFAULTS, torus: q.get('torus') === '0' ? false : DEFAULTS.torus };
    for (const k of ['budget', 'sep', 'speed', 'brush'] as const) if (q.get(k)) this.P[k] = parseFloat(q.get(k)!);
    if (q.get('grid')) this.P.grid = q.get('grid')!;
    if (q.get('channel')) this.P.channel = parseInt(q.get('channel')!, 10) || 0;
    // models/ next to the page holds the models from web/models.js (the dev server serves the same).
    this.listURL = new URL(q.get('list') || 'models/index.json', location.href);
    this.emit();
  }

  // ------------------------------------------------------------------ React bridge
  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; };
  getSnapshot = () => this.snap;
  private emit() {
    this.snap = {
      ...this.P, ready: this.ready, error: this.error, entries: this.entries, released: this.released,
      running: this.running, H: this.H, W: this.Wd, C: this.C, backend: this.ready ? tf.getBackend() : '',
      rate: this.rate, hud: this.hud, hint: this.hint,
    };
    for (const fn of this.listeners) fn();
  }

  // ------------------------------------------------------------------ start-up
  async start() {
    try {
      const all = await fetchJSON<Entry[]>(this.listURL);
      const want = this.q.get('backend') || ((navigator as { gpu?: unknown }).gpu ? 'webgpu' : 'webgl');
      const ok = await tf.setBackend(want).catch(() => false);
      if (!ok) await tf.setBackend('webgl').catch(() => tf.setBackend('cpu'));
      await tf.ready();

      const only = (this.q.get('models') || '').split(',').map((s) => s.trim()).filter(Boolean);
      this.entries = all.filter((e) => !only.length || only.some((p) => e.name.startsWith(p)));
      if (!this.entries.length) throw new Error('no models match ?models=');
      const names = this.entries.map((e) => e.name), want2 = this.q.get('model');
      // exact name first, else the first name starting with it
      this.P.model = (want2 && (names.find((n) => n === want2) || names.find((n) => n.startsWith(want2)))) || names[0];

      this.W8 = await this.weights(this.P.model);
      this.model = new InkNCA(this.W8);
      this.C = this.W8.hidden;
      this.P.channel = Math.min(Math.max(this.P.channel, 0), this.C);
      this.P.fire = this.q.get('fire') ? parseFloat(this.q.get('fire')!) : this.W8.fire;
      this.ready = true;
      this.installRecorderHook();
      this.setGrid();
      if (this.q.get('preset') === 'one') this.presetOne();
      if (this.q.get('preset') === 'two') this.presetTwo();
      if (this.q.get('release')) this.release();
      requestAnimationFrame(this.loop);
    } catch (e) {
      this.error = (e as Error).message;
      this.hud = [{ pre: this.error }];
      this.emit();
    }
  }

  private weights(name: string): Promise<Weights> {
    if (!this.loaded.has(name)) {
      const e = this.entries.find((x) => x.name === name)!;
      this.loaded.set(name, fetchJSON<Weights>(new URL(e.file, this.listURL)).catch((err) => {
        this.loaded.delete(name);
        throw err;
      }));
    }
    return this.loaded.get(name)!;
  }

  // ------------------------------------------------------------------ canvas
  attach(canvas: HTMLCanvasElement | null) {
    this.canvas = canvas;
    this.ctx = canvas ? canvas.getContext('2d') : null;
    this.render();
  }
  /** Size of the canvas's backing store in device pixels (its CSS size is set by React). */
  resize(width: number, height: number) {
    if (!this.canvas) return;
    this.canvas.width = width;
    this.canvas.height = height;
    this.render();
  }

  // ------------------------------------------------------------------ settings from the panel
  set<K extends keyof Settings>(key: K, value: Settings[K]) {
    this.P[key] = value;
    if (key === 'budget' && !this.released) this.capToBudget();
    if (key === 'torus') this.win = null;
    if (key === 'grid') return this.setGrid();
    if (key === 'model') return void this.setModel();
    this.render();
  }
  setTool(tool: Tool) { this.P.tool = tool; this.render(); }

  private budget = () => this.P.budget * this.W8.budget;
  private used = () => { let s = 0; for (const v of this.paint) s += v; return s; };
  private remaining = () => Math.max(0, this.budget() - this.used());
  // Site lookup for the brush tools: wraps around on a torus, -1 off the paper otherwise.
  private idx(y: number, x: number) {
    const { H, Wd } = this;
    if (this.P.torus) return (((y % H) + H) % H) * Wd + (((x % Wd) + Wd) % Wd);
    return y < 0 || y >= H || x < 0 || x >= Wd ? -1 : y * Wd + x;
  }

  private setGrid() {
    [this.H, this.Wd] = this.P.grid.split('x').map(Number);
    this.model.setGrid(this.H, this.Wd, this.P.torus);
    this.off.width = this.Wd;
    this.off.height = this.H;
    this.clearAll();
  }
  private async setModel() {
    const name = this.P.model;
    let w: Weights;
    try { w = await this.weights(name); } catch (e) { this.status = (e as Error).message; this.render(); return; }
    if (this.P.model !== name) return;  // another model was picked while this one loaded
    this.W8 = w;
    this.model = new InkNCA(w);
    this.C = w.hidden;
    this.model.setGrid(this.H, this.Wd, this.P.torus);
    this.P.fire = w.fire;
    this.P.channel = Math.min(this.P.channel, this.C);
    if (this.released) this.unrelease();
    this.status = '';
    this.render();
  }

  // ------------------------------------------------------------------ drawing the plan
  private stamp(cy: number, cx: number, r: number, amount: number) {
    amount = Math.min(amount, this.remaining());
    if (amount <= 0) return;
    const R = Math.ceil(r * 2.5), cells: [number, number][] = [];
    let tot = 0;
    for (let y = Math.floor(cy - R); y <= cy + R; y++)
      for (let x = Math.floor(cx - R); x <= cx + R; x++) {
        const i = this.idx(y, x), g = Math.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * r * r));
        if (i >= 0 && g > 0.02) { cells.push([i, g]); tot += g; }
      }
    for (const [i, g] of cells) this.paint[i] += amount * g / tot;
  }
  private pour(a: Pt, b: Pt) {
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 0.5));
    const each = POUR * this.budget() / n;
    for (let k = 1; k <= n; k++)
      this.stamp(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n, this.P.brush, each);
  }
  private capToBudget() {
    const u = this.used(), B = this.budget();
    if (u > B) for (let i = 0; i < this.paint.length; i++) this.paint[i] *= B / u;
  }
  // Starting layouts for ?preset=one|two (for setting up figures).
  private presetOne() { this.clearAll(); this.stamp(this.H / 2, this.Wd / 2, 2.2, this.budget()); this.render(); }
  private presetTwo() {
    this.clearAll();
    const B = this.budget(), { H, Wd } = this, s = this.P.sep;
    this.stamp(H / 2, Wd / 2 - s / 2, 1.6, B / 2);
    this.stamp(H / 2, Wd / 2 + s / 2, 1.6, B / 2);
    this.render();
  }

  // ------------------------------------------------------------------ simulation lifecycle
  private dispose() { this.ink?.dispose(); this.h?.dispose(); this.ink = this.h = null; }
  private reset() { this.epoch++; this.win = null; this.active = null; this.running = false; this.released = false; this.t = 0; }
  clearAll() {
    this.reset();
    this.dispose();
    this.paint = new Float32Array(this.H * this.Wd);
    this.P.tool = 'draw';
    this.status = '';
    this.render();
  }
  /** Drop the simulation, keep the drawing. */
  unrelease() {
    this.reset();
    this.dispose();
    this.P.tool = 'draw';
    this.status = '';
    this.render();
  }
  release() {
    if (this.released) return;
    const u = this.used();
    if (u <= 0) { this.status = 'draw some ink first'; this.render(); return; }
    this.ink = tf.tensor4d(Float32Array.from(this.paint), [1, this.H, this.Wd, 1]);
    this.h = tf.zeros([1, this.H, this.Wd, this.C]);
    this.released = true; this.running = true; this.t = 0; this.drawing = false;
    this.win = null; this.active = null; this.epoch++;
    if (this.P.tool === 'draw') this.P.tool = 'smudge';
    this.status = `${fmt(100 * u / this.budget(), 0)}% of the pot`;
    this.render();
  }
  /** Main button: release the ink, or go back to the drawing. */
  toggleRelease() { if (this.released) this.unrelease(); else this.release(); }
  /** Second button: clear the paper while drawing; pause / play while running. */
  playOrClear() {
    if (!this.released) return this.clearAll();
    this.running = !this.running;
    this.render();
  }
  stepOnce() {
    if (!this.released) return;
    this.running = false;
    this.win = null;
    this.doStep();
    this.render();
  }
  forget() {
    if (!this.released) return;
    this.h!.dispose();
    this.h = tf.zeros([1, this.H, this.Wd, this.C]);
    this.status = 'memory cleared';
    this.render();
  }

  // Simulate only the rows and columns holding ink or memory, plus a margin wider than either can spread (1 site per
  // step) before the next check. Blank paper stays blank, so this doesn't change the result. Sizes are rounded up to
  // multiples of 16 so the GPU compiles few shapes.
  private updateWindow(steps: number) {
    const { H, Wd, active } = this;
    if (!active || active.length !== H + Wd) { this.win = null; return; }
    const M = steps + 3;
    const rows = Array.from(active.subarray(0, H), (v) => +(v > EPS));
    const cols = Array.from(active.subarray(H), (v) => +(v > EPS));
    const span = (v: number[]): [number, number] => {
      const lo = v.indexOf(1), hi = v.lastIndexOf(1);
      return lo < 0 ? [0, 0] : [lo, hi + 1];
    };
    const fitw = ([lo, hi]: [number, number], n: number) => {
      lo = Math.max(0, lo - M); hi = Math.min(n, hi + M);
      const len = Math.min(n, Math.ceil((hi - lo) / 16) * 16);
      return [Math.max(0, Math.min(lo, n - len)), len];
    };
    const [y0, hh] = fitw(span(rows), H), [x0, ww] = fitw(span(cols), Wd);
    const edge = y0 === 0 || x0 === 0 || y0 + hh === H || x0 + ww === Wd;
    this.win = hh * ww >= 0.8 * H * Wd || (this.P.torus && edge) ? null : [y0, x0, hh, ww];
  }
  private doStep() {
    const { H, Wd, C, win } = this;
    const [y0, x0, hh, ww] = win || [0, 0, H, Wd];
    this.model.setGrid(hh, ww, !win && this.P.torus);  // a window never wraps; only the full grid is a torus
    const fire = this.P.fire >= 1 ? null
      : tf.tidy(() => tf.randomUniform([1, hh, ww, 1]).less(this.P.fire).toFloat() as tf.Tensor4D);
    const ink = this.ink!, h = this.h!;
    if (!win) {
      const o = this.model.step(ink, h, fire);
      ink.dispose(); h.dispose();
      this.ink = o.ink; this.h = o.h;
    } else {
      const put = (full: tf.Tensor4D, part: tf.Tensor4D) => tf.tidy(() => {
        const c = full.shape[3];
        const mid = tf.concat([full.slice([0, y0, 0, 0], [1, hh, x0, c]), part,
        full.slice([0, y0, x0 + ww, 0], [1, hh, Wd - x0 - ww, c])], 2);
        return tf.concat([full.slice([0, 0, 0, 0], [1, y0, Wd, c]), mid,
        full.slice([0, y0 + hh, 0, 0], [1, H - y0 - hh, Wd, c])], 1) as tf.Tensor4D;
      });
      const ci = ink.slice([0, y0, x0, 0], [1, hh, ww, 1]), ch = h.slice([0, y0, x0, 0], [1, hh, ww, C]);
      const o = this.model.step(ci, ch, fire);
      const ni = put(ink, o.ink), nh = put(h, o.h);
      [ci, ch, o.ink, o.h, ink, h].forEach((x) => x.dispose());
      this.ink = ni; this.h = nh;
    }
    fire?.dispose();
    this.t++;
  }

  // ------------------------------------------------------------------ smudge and magnet (conserve ink, carry memory)
  private smudge(p0: Pt, p1: Pt) {
    this.win = null; this.active = null;
    const { H, Wd, C } = this;
    const a = this.ink!.dataSync().slice(), hh = this.h!.dataSync().slice();
    const r = this.P.brush + 1, s = 0.6;
    let [y, x] = p0;
    const steps = Math.max(Math.abs(p1[0] - y), Math.abs(p1[1] - x));
    for (let k = 0; k < steps; k++) {
      const sy = Math.sign(Math.round(p1[0]) - Math.round(y)), sx = Math.sign(Math.round(p1[1]) - Math.round(x));
      if (!sy && !sx) break;
      const old = a.slice(), oldH = hh.slice(), cy = Math.round(y), cx = Math.round(x);
      for (let yy = cy - Math.ceil(r); yy <= cy + Math.ceil(r); yy++)
        for (let xx = cx - Math.ceil(r); xx <= cx + Math.ceil(r); xx++) {
          if ((yy - cy) ** 2 + (xx - cx) ** 2 > r * r) continue;
          const i = this.idx(yy, xx), j = this.idx(yy + sy, xx + sx);
          if (i < 0 || j < 0) continue;
          const amt = old[i] * s;
          if (amt <= 0) continue;
          const wNew = amt / (a[j] + amt);
          for (let c = 0; c < C; c++) hh[j * C + c] = (1 - wNew) * hh[j * C + c] + wNew * oldH[i * C + c];
          a[i] -= amt; a[j] += amt;
        }
      y += sy; x += sx;
    }
    this.ink!.dispose(); this.ink = tf.tensor4d(a, [1, H, Wd, 1]);
    this.h!.dispose(); this.h = tf.tensor4d(hh, [1, H, Wd, C]);
  }
  private async magnet(c: Pt) {
    this.win = null; this.active = null;
    const e = this.epoch;
    const [a, oh] = await Promise.all([this.ink!.data(), this.h!.data()]) as [Float32Array, Float32Array];
    if (e !== this.epoch || !this.released) return;
    const { H, Wd, C } = this, r = this.P.brush + 1, k = this.P.pull;
    const na = a.slice(), hs = new Float32Array(oh.length), out = new Float32Array(a.length), touched: number[] = [];
    const [cy, cx] = c;
    for (let yy = Math.floor(cy - r); yy <= Math.ceil(cy + r); yy++)
      for (let xx = Math.floor(cx - r); xx <= Math.ceil(cx + r); xx++) {
        const dy = cy - yy, dx = cx - xx, d = Math.hypot(dy, dx), i = this.idx(yy, xx);
        if (d >= r || d < 0.5 || i < 0) continue;
        const amt = a[i] * k * (1 - d / r);
        if (amt <= 0) continue;
        const py = yy + dy / d, px = xx + dx / d, y0 = Math.floor(py), x0 = Math.floor(px), fy = py - y0, fx = px - x0;
        let sent = 0;
        for (const [ty, tx, w] of [[y0, x0, (1 - fy) * (1 - fx)], [y0, x0 + 1, (1 - fy) * fx],
        [y0 + 1, x0, fy * (1 - fx)], [y0 + 1, x0 + 1, fy * fx]]) {
          const j = this.idx(ty, tx);
          if (w <= 0 || j < 0) continue;
          const m = amt * w;
          na[j] += m; sent += m; touched.push(j);
          for (let qq = 0; qq < C; qq++) hs[j * C + qq] += m * oh[i * C + qq];
        }
        na[i] -= sent; out[i] += sent; touched.push(i);
      }
    const nh = oh.slice();
    for (const j of new Set(touched)) {
      if (na[j] <= 1e-12) continue;
      const stay = a[j] - out[j];
      for (let qq = 0; qq < C; qq++) nh[j * C + qq] = (stay * oh[j * C + qq] + hs[j * C + qq]) / na[j];
    }
    this.ink!.dispose(); this.ink = tf.tensor4d(na, [1, H, Wd, 1]);
    this.h!.dispose(); this.h = tf.tensor4d(nh, [1, H, Wd, C]);
  }

  // ------------------------------------------------------------------ rendering
  // Hidden channel k (1..C): positive values in hue (k-1)/C of the wheel, negative values shifted by 0.2 of a
  // turn, saturation 220/255, brightness 230/255, opacity |value| / hclip. Zero (all empty paper, since the
  // rule has no biases) is transparent, +-hclip opaque. Drawn over the paper.
  colour(k: number, neg = false): [number, number, number] {
    const hh = (((k - 1) / this.C + (neg ? 0.2 : 0)) % 1) * 6, s = 220 / 255, v = 230;
    const i = Math.floor(hh) % 6, f = hh - Math.floor(hh);
    const p = v * (1 - s), qq = v * (1 - s * f), u = v * (1 - s * (1 - f));
    return ([[v, u, p], [qq, v, p], [p, v, u], [p, qq, v], [u, p, v], [v, p, qq]] as [number, number, number][])[i];
  }
  private hiddenData() {
    return tf.tidy(() => this.h!.slice([0, 0, 0, this.P.channel - 1], [1, this.H, this.Wd, 1])).dataSync() as Float32Array;
  }
  // RGBA pixels of one channel into d: k = 0 the ink, k >= 1 hidden channel k from hv (that channel's values,
  // one per site). Hidden channels are partly transparent (drawn over the paper).
  private fillPixels(d: Uint8ClampedArray, k: number, a: Float32Array, hv: Float32Array | null) {
    if (k > 0 && hv) {
      const pos = this.colour(k), neg = this.colour(k, true), clip = this.W8.hclip || 4;
      for (let i = 0; i < hv.length; i++) {
        const [r, g, b] = hv[i] < 0 ? neg : pos;
        d[4 * i] = r; d[4 * i + 1] = g; d[4 * i + 2] = b;
        d[4 * i + 3] = 255 * Math.min(Math.abs(hv[i]) / clip, 1);
      }
      return;
    }
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      const g = 255 * (1 - Math.min(Math.max(v, 0), 1));
      let r = g, gg = g, b = g;
      if (v > 1) {
        const e = Math.min(Math.log(v) / Math.log(8), 1);
        r = 20 * (1 - e); gg = 40 * (1 - e) + 60 * e; b = 60 + 170 * e;
      }
      d[4 * i] = r; d[4 * i + 1] = gg; d[4 * i + 2] = b; d[4 * i + 3] = 255;
    }
  }
  private render(pre?: Float32Array | null, preH?: Float32Array | null) {
    const { H, Wd, canvas, ctx } = this;
    if (!this.ready || !H || !this.paint.length) return this.emit();
    let total = 0;
    const img = this.octx.createImageData(Wd, H), d = img.data;
    if (this.released) {
      const a = pre || (this.ink!.dataSync() as Float32Array);
      for (let i = 0; i < a.length; i++) total += a[i];
      this.fillPixels(d, this.P.channel, a, this.P.channel > 0 ? preH || this.hiddenData() : null);
    } else {  // the plan, in blue: light -> blue at density 1 -> navy when piled up
      const paint = this.paint;
      for (let i = 0; i < paint.length; i++) {
        const v = paint[i];
        total += v;
        const e = Math.min(v, 1), x = v > 1 ? Math.min(Math.log(v) / Math.log(8), 1) : 0;
        d[4 * i] = (255 - 213 * e) * (1 - 0.7 * x); d[4 * i + 1] = (255 - 135 * e) * (1 - 0.7 * x);
        d[4 * i + 2] = (255 - 41 * e) * (1 - 0.45 * x); d[4 * i + 3] = 255;
      }
    }
    if (canvas && ctx && canvas.width) {
      this.octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);  // hidden channels are partly transparent over the paper
      ctx.drawImage(this.off, 0, 0, canvas.width, canvas.height);
      if (!this.released) this.drawWheel(); else this.drawBrush();
    }
    this.hint = !this.released && total === 0;
    const st = this.status ? [{ pre: this.status }] : [];
    this.hud = this.released
      ? [{ pre: 'step ', b: String(this.t) }, { pre: 'ink ', b: fmt(total, 1) },
      ...(this.P.channel > 0 ? [{ pre: 'hidden ', b: String(this.P.channel) }] : []), ...st]
      : [{ pre: 'ink left to draw: ', b: `${fmt(100 * this.remaining() / this.budget(), 0)}%`, post: ` of ${fmt(this.budget(), 1)}` }, ...st];
    this.emit();
  }
  private drawBrush() {
    const { canvas, ctx, hover } = this;
    if (this.P.tool === 'draw' || !hover || !canvas || !ctx) return;
    const sc = canvas.width / this.Wd, r = (this.P.brush + 1) * sc;
    ctx.save();
    ctx.beginPath();
    ctx.arc((hover[1] + 0.5) * sc, (hover[0] + 0.5) * sc, r, 0, 2 * Math.PI);
    ctx.lineWidth = 1.5 * (window.devicePixelRatio || 1);
    ctx.strokeStyle = this.P.tool === 'magnet' ? 'rgba(227,73,72,0.8)' : 'rgba(42,120,214,0.8)';
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.restore();
  }
  private drawWheel() {  // ink pot next to the cursor: the arc is what is left
    const { canvas, ctx, hover } = this;
    if (this.P.tool !== 'draw' || !hover || !canvas || !ctx) return;
    const sc = canvas.width / this.Wd, R = Math.max(10, canvas.width / 40);
    const x = (hover[1] + 0.5) * sc + R * 1.6, y = (hover[0] + 0.5) * sc - R * 1.6, f = this.remaining() / this.budget();
    ctx.save();
    ctx.lineWidth = R * 0.32;
    ctx.beginPath(); ctx.arc(x, y, R, 0, 2 * Math.PI); ctx.strokeStyle = 'rgba(120,120,120,0.25)'; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, R, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * f);
    ctx.strokeStyle = f > 0.1 ? '#2a78d6' : '#e34948'; ctx.stroke();
    ctx.font = `600 ${Math.round(R * 0.62)}px system-ui, sans-serif`;
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillStyle = '#1b1b1a';
    ctx.fillText(f > 0 ? `${Math.round(100 * f)}%` : 'empty', x, y);
    ctx.restore();
  }

  // ------------------------------------------------------------------ pointer
  private cell(ev: { clientX: number; clientY: number }): Pt {
    const r = this.canvas!.getBoundingClientRect();
    return [(ev.clientY - r.top) / r.height * this.H - 0.5, (ev.clientX - r.left) / r.width * this.Wd - 0.5];
  }
  pointerDown(ev: PointerEvent) {
    if (!this.ready) return;
    this.canvas!.setPointerCapture(ev.pointerId);
    this.drawing = true;
    this.last = this.hover = this.cell(ev);
    if (this.released && this.P.tool === 'draw') this.setTool('smudge');  // after release, dragging smudges
  }
  pointerMove(ev: PointerEvent) {
    if (!this.ready) return;
    const p = this.cell(ev);
    this.hover = p;
    if (!this.drawing) { if (!this.released || !this.running) this.render(); return; }
    const last = this.last!;
    if (this.P.tool === 'smudge' && this.released &&
      (Math.round(p[0]) !== Math.round(last[0]) || Math.round(p[1]) !== Math.round(last[1]))) {
      this.smudge(last, p);
      this.last = p;
      this.render();
    }
  }
  pointerUp() { this.drawing = false; }
  pointerLeave() { this.hover = null; if (this.ready && (!this.released || !this.running)) this.render(); }

  // ------------------------------------------------------------------ backend
  async switchBackend(name: string) {
    this.epoch++;
    let si: Float32Array | null = null, sh: Float32Array | null = null;
    if (this.ink) {
      [si, sh] = await Promise.all([this.ink.data(), this.h!.data()]) as [Float32Array, Float32Array];
      this.dispose();
    }
    let ok = false;
    try { ok = await tf.setBackend(name); } catch { ok = false; }
    if (!ok) await tf.setBackend('webgl');
    await tf.ready();
    this.model = new InkNCA(this.W8);
    this.model.setGrid(this.H, this.Wd, this.P.torus);
    if (si && sh) {
      this.ink = tf.tensor4d(si, [1, this.H, this.Wd, 1]);
      this.h = tf.tensor4d(sh, [1, this.H, this.Wd, this.C]);
    }
    this.win = null;
    this.status = ok ? '' : `${name} unavailable`;
    this.render();
  }

  // ------------------------------------------------------------------ recorder hook (record/index.html)
  // window.inkNCA.onFrame, when set, is awaited after every frame in which the simulation advanced, so the
  // simulation waits while a frame is saved. snapshot() reads the full state; pixels() draws one channel.
  private hook!: { onFrame: null | (() => Promise<void>) };
  private installRecorderHook() {
    const self = this;
    this.hook = {
      onFrame: null,
      info: () => ({ H: self.H, W: self.Wd, C: self.C, t: self.t, released: self.released, running: self.running, model: self.P.model }),
      async snapshot() {
        if (!self.released) return null;
        const [a, hAll] = await Promise.all([self.ink!.data(), self.h!.data()]);
        return { t: self.t, H: self.H, W: self.Wd, C: self.C, ink: a, h: hAll };
      },
      // RGBA (Uint8ClampedArray, H*W*4) of channel k from a snapshot, composited over white paper.
      pixels(snap: { H: number; W: number; C: number; ink: Float32Array; h: Float32Array }, k: number) {
        const n = snap.H * snap.W, d = new Uint8ClampedArray(4 * n);
        let hv: Float32Array | null = null;
        if (k > 0) { hv = new Float32Array(n); for (let i = 0; i < n; i++) hv[i] = snap.h[i * snap.C + k - 1]; }
        self.fillPixels(d, k, snap.ink, hv);
        for (let i = 0; i < n; i++) {
          const al = d[4 * i + 3] / 255;
          for (let c = 0; c < 3; c++) d[4 * i + c] = d[4 * i + c] * al + 255 * (1 - al);
          d[4 * i + 3] = 255;
        }
        return d;
      },
      colour: (k: number) => self.colour(k),
    } as typeof this.hook;
    (window as unknown as { inkNCA: unknown }).inkNCA = this.hook;
  }

  // ------------------------------------------------------------------ loop
  private busy = false;
  private stepsDone = 0;
  private rateT0 = performance.now();
  private async frame() {
    if (!this.released && this.drawing && this.P.tool === 'draw' && this.hover) {
      this.pour(this.last!, this.hover);
      this.last = this.hover;
      this.render();
    }
    const pulling = this.released && this.drawing && this.P.tool === 'magnet' && this.hover;
    if (pulling) await this.magnet(this.hover!);
    const e = this.epoch;
    if (this.released && this.running) {
      this.updateWindow(this.P.speed);
      for (let i = 0; i < this.P.speed; i++) this.doStep();
      this.stepsDone += this.P.speed;
    }
    if (pulling || (this.released && this.running)) {
      const ch = this.P.channel;
      const hs = ch > 0 ? tf.tidy(() => this.h!.slice([0, 0, 0, ch - 1], [1, this.H, this.Wd, 1])) : null;
      const act = InkNCA.activity(this.ink!, this.h!);
      const [a, active, hv] = await Promise.all([this.ink!.data(), act.data(), hs ? hs.data() : null]) as
        [Float32Array, Float32Array, Float32Array | null];
      hs?.dispose(); act.dispose();
      if (e === this.epoch && this.released) {
        this.active = active;
        this.render(a, hv && hv.length === this.H * this.Wd ? hv : null);
      }
      if (e === this.epoch && this.released && this.running && this.hook.onFrame) await this.hook.onFrame();
    }
  }
  private loop = () => {
    if (!this.busy) {
      this.busy = true;
      // A model switch or reset can dispose the ink while a frame reads it; that frame is just skipped.
      this.frame().catch((err) => { if (this.ink) console.error(err); }).finally(() => { this.busy = false; });
    }
    const now = performance.now();
    if (now - this.rateT0 > 1000) {
      const rate = this.released && this.running
        ? `${Math.round(this.stepsDone * 1000 / (now - this.rateT0))} steps/s on ${tf.getBackend()}` : '';
      this.stepsDone = 0;
      this.rateT0 = now;
      if (rate !== this.rate) { this.rate = rate; this.emit(); }
    }
    requestAnimationFrame(this.loop);
  };
}
