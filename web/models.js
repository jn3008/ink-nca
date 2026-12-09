// Models in the website build (npm run build -> dist/).
//
// The first model is the default. Comment a model out to leave it out of the build: the build then contains no
// trace of it. Each model is copied into the build as models/<menu name>.json (so file names don't show version
// numbers), without the checkpoint path and training iteration stored in its weights.
// Changing a menu name changes what ?model= must match.

/**
 * @typedef {object} SiteModel
 * @property {string} file  weights file in models/
 * @property {string} name  menu name
 * @property {string} [note]  shown in brackets after the name
 */

/** @type {SiteModel[]} */
export default [
  { file: "bee-1.0.json", name: "bee", note: "16 hidden" },
  { file: "bee-1.1.json", name: "bee lite", note: "14 hidden" },
  { file: "lizard-1.1.json", name: "lizard lite", note: "14 hidden" },
];
