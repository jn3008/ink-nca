import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { Engine } from './engine/Engine';
import Panel from './Panel';

const NARROW = '(max-width: 520px)';

export default function App({ engine }: { engine: Engine }) {
  const s = useSyncExternalStore(engine.subscribe, engine.getSnapshot);
  const showPanel = engine.q.get('panel') !== '0';
  // ?height=auto: for an iframe in an article. The canvas fills the width only, and the page tells the parent how
  // tall it is (a {type: 'frame-height', height} message) so the frame can fit it.
  const autoHeight = engine.q.get('height') === 'auto';
  const area = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 0, h: 0, shift: 0 });

  const canvasRef = useCallback((c: HTMLCanvasElement | null) => engine.attach(c), [engine]);

  // The canvas keeps the grid's aspect ratio and fills as much of its area as it can. When it is height-limited it
  // sits centred, and the panel is pulled left to meet it, so canvas and panel stay together as one centred group.
  useLayoutEffect(() => {
    const el = area.current;
    if (!el || !s.H) return;
    const fit = () => {
      const narrow = matchMedia(NARROW).matches, cs = getComputedStyle(el);
      const aw = el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      const ah = narrow || autoHeight ? Infinity : el.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
      const sc = Math.max(0.5, Math.min(aw / s.W, ah / s.H));
      const dpr = window.devicePixelRatio || 1;
      setBox({ w: Math.floor(s.W * sc), h: Math.floor(s.H * sc), shift: narrow ? 0 : Math.floor((aw - s.W * sc) / 2) });
      engine.resize(Math.round(s.W * sc * dpr), Math.round(s.H * sc * dpr));
    };
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [engine, s.H, s.W, autoHeight]);

  useEffect(() => {
    if (!autoHeight) return;
    document.documentElement.classList.add('auto-height');
    const root = document.getElementById('root')!;
    const post = () => parent.postMessage({ type: 'frame-height', height: root.offsetHeight }, '*');
    const ro = new ResizeObserver(post);
    ro.observe(root);
    return () => ro.disconnect();
  }, [autoHeight]);

  // Keyboard: space plays/pauses (or releases), r goes back to the drawing.
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.target as HTMLElement).matches?.('input, select, textarea')) return;
      if (ev.code === 'Space') { ev.preventDefault(); if (engine.getSnapshot().released) engine.playOrClear(); else engine.release(); }
      else if (ev.key === 'r' && engine.getSnapshot().released) engine.unrelease();
    };
    addEventListener('keydown', onKey);
    return () => removeEventListener('keydown', onKey);
  }, [engine]);

  return (
    <>
      <div className="area" ref={area}>
        <div className="paper">
          <canvas
            ref={canvasRef}
            className="view"
            style={{ width: box.w || undefined, height: box.h || undefined }}
            onPointerDown={(e) => engine.pointerDown(e.nativeEvent)}
            onPointerMove={(e) => engine.pointerMove(e.nativeEvent)}
            onPointerUp={() => engine.pointerUp()}
            onPointerCancel={() => engine.pointerUp()}
            onPointerLeave={() => engine.pointerLeave()}
          />
          <div className="hud">
            {s.hud.map((p, i) => (
              <Fragment key={i}>
                {i > 0 && '     __  '}
                {p.pre}{p.b !== undefined && <b>{p.b}</b>}{p.post}
              </Fragment>
            ))}
          </div>
          {s.hint && <div className="hint"><span>Draw some ink, then press <b>Release ink</b></span></div>}
        </div>
      </div>
      {showPanel && s.ready && <Panel engine={engine} s={s} shift={box.shift} />}
    </>
  );
}
