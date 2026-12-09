import type { Engine, Settings, Snapshot, Tool } from './engine/Engine';
import { fmt } from './engine/Engine';

const GRIDS = ['64x64', '72x160', '80x80', '96x96', '128x128', '128x256', '192x192', '256x256'];
const TOOLS: [Tool, string][] = [['draw', 'Draw'], ['smudge', 'Smudge'], ['magnet', 'Magnet']];

type NumKey = 'budget' | 'brush' | 'speed' | 'fire' | 'pull';

function Slider({ engine, s, k, label, min, max, step, show }: {
  engine: Engine; s: Snapshot; k: NumKey; label: string; min: number; max: number; step: number; show: (v: number) => string;
}) {
  return (
    <label className="slider">
      <span className="k">{label} <output>{show(s[k])}</output></span>
      <input type="range" min={min} max={max} step={step} value={s[k]}
        onChange={(e) => engine.set(k, parseFloat(e.target.value))} />
    </label>
  );
}

export default function Panel({ engine, s, shift }: { engine: Engine; s: Snapshot; shift: number }) {
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => engine.set(k, v);
  return (
    <aside className="panel" style={{ transform: shift ? `translateX(${-shift}px)` : undefined }}>
      <div className="row">
        <button className={s.released ? '' : 'primary'} onClick={() => engine.toggleRelease()}>
          {s.released ? 'Back to draw' : 'Release ink'}
        </button>
        {/* Drawing: clears the paper. Running: pauses and resumes. */}
        <button onClick={() => engine.playOrClear()}>{!s.released ? 'Clear' : s.running ? 'Pause' : 'Play'}</button>
      </div>
      <div>
        <span className="k">Tool</span>
        <div className="seg" role="group" aria-label="Tool">
          {TOOLS.map(([t, name]) => (
            <button key={t} aria-pressed={s.tool === t} disabled={(t === 'draw') === s.released}
              onClick={() => engine.setTool(t)}>{name}</button>
          ))}
        </div>
      </div>
      <Slider engine={engine} s={s} k="brush" label="Brush" min={1} max={16} step={0.5} show={(v) => fmt(v, 1)} />
      <details>
        <summary>More</summary>
        <div>
          <Slider engine={engine} s={s} k="budget" label="Ink budget" min={0.1} max={2} step={0.05} show={(v) => `${fmt(v, 2)}×`} />
          <label>
            <span className="k">Channel</span>
            <select value={s.channel} onChange={(e) => set('channel', parseInt(e.target.value, 10))}>
              <option value={0}>0 (ink)</option>
              {Array.from({ length: s.C }, (_, i) => i + 1).map((k) => {
                const [r, g, b] = engine.colour(k);
                return <option key={k} value={k} style={{ color: `rgb(${r | 0},${g | 0},${b | 0})` }}>{k} (hidden)</option>;
              })}
            </select>
          </label>
          <label>
            <span className="k">Model</span>
            <select value={s.model} onChange={(e) => set('model', e.target.value)}>
              {s.entries.map((e) => <option key={e.name} value={e.name}>{e.note ? `${e.name} (${e.note})` : e.name}</option>)}
            </select>
          </label>
          <label>
            <span className="k">Grid</span>
            <select value={s.grid} onChange={(e) => set('grid', e.target.value)}>
              {(GRIDS.includes(s.grid) ? GRIDS : [...GRIDS, s.grid]).map((g) => <option key={g}>{g}</option>)}
            </select>
          </label>
          <Slider engine={engine} s={s} k="speed" label="Steps / frame" min={1} max={20} step={1} show={(v) => fmt(v, 0)} />
          <Slider engine={engine} s={s} k="fire" label="Firing rate" min={0.1} max={1} step={0.05} show={(v) => fmt(v, 2)} />
          <Slider engine={engine} s={s} k="pull" label="Magnet pull" min={0.02} max={1.0} step={0.02} show={(v) => fmt(v, 2)} />
          <div className="row">
            <button disabled={!s.released} onClick={() => engine.stepOnce()}>Step</button>
            <button disabled={!s.released} onClick={() => engine.forget()} title="Set every site's hidden memory to zero">Forget</button>
          </div>
          <label className="check">
            <input type="checkbox" checked={s.torus} onChange={(e) => set('torus', e.target.checked)} /> Wrap edges (torus)
          </label>
          <label>
            <span className="k">Backend</span>
            <select value={s.backend} onChange={(e) => void engine.switchBackend(e.target.value)}>
              {['webgpu', 'webgl', 'cpu'].map((b) => <option key={b}>{b}</option>)}
            </select>
          </label>
          <div className="rate">{s.rate}</div>
        </div>
      </details>
    </aside>
  );
}
