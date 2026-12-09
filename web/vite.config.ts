import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import SITE_MODELS from './models.js';  // Vite restarts the dev server when this file changes

const MODELS = resolve(__dirname, 'models');  // every exported model (export_weights.py writes here)

interface Model { name: string; note: string; source: string; file: string }

// Check models.js and give each model the file name it is published under: <slug of its menu name>.json, so the
// build's file names carry no version numbers.
function readList(): Model[] {
  const seen = new Set<string>();
  const models = SITE_MODELS.map(({ file: source, name, note = '' }, i) => {
    const where = `models.js, model ${i + 1} (${name})`;
    if (!source || !name) throw new Error(`${where}: needs a file and a name`);
    if (!existsSync(resolve(MODELS, source))) throw new Error(`${where}: models/${source} not found`);
    const file = name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') + '.json';
    if (seen.has(file)) throw new Error(`${where}: another model already uses this name`);
    seen.add(file);
    return { name, note, source, file };
  });
  if (!models.length) throw new Error('models.js lists no models');
  return models;
}

// A model's weights for publishing: without the checkpoint path and training iteration, which name the run.
function weights(m: Model): string {
  const { source: _source, iter: _iter, ...w } = JSON.parse(readFileSync(resolve(MODELS, m.source), 'utf8'));
  return JSON.stringify(w);
}

const index = (models: Model[]) =>
  '[\n' + models.map(({ name, note, file }) => '  ' + JSON.stringify(note ? { name, note, file } : { name, file })).join(',\n') + '\n]\n';

// The models listed in models.js, at models/ next to the page: written into the build, and served by the dev server.
function siteModels(): Plugin {
  return {
    name: 'site-models',
    configureServer(server) {
      server.middlewares.use('/models', (req, res, next) => {
        const path = (req.url || '/').split('?')[0].replace(/^\//, '');
        let models: Model[];
        try { models = readList(); } catch (e) { res.statusCode = 500; res.end(String(e)); return; }
        const m = models.find((x) => x.file === path);
        if (path !== 'index.json' && !m) return next();
        res.setHeader('Content-Type', 'application/json');
        res.end(m ? weights(m) : index(models));
      });
    },
    generateBundle() {
      const models = readList();
      this.emitFile({ type: 'asset', fileName: 'models/index.json', source: index(models) });
      for (const m of models)
        this.emitFile({ type: 'asset', fileName: `models/${m.file}`, source: weights(m) });
    },
  };
}

export default defineConfig({
  plugins: [react(), siteModels()],
  base: './',  // relative asset paths, so the built page works from any folder or site
  // TensorFlow.js alone is ~2.4 MB (~420 kB gzipped), so the usual 500 kB chunk warning doesn't help here.
  build: { outDir: 'dist', emptyOutDir: true, chunkSizeWarningLimit: 3000 },
});
