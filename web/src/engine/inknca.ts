// Typed access to the simulation core, inknca-core.js (a plain-JS port of inknca/model.py).
// That file expects a global `tf` (it only touches it when a model is built or stepped) and defines window.InkNCA.
import * as tf from '@tensorflow/tfjs';
import './inknca-core.js';

(window as unknown as { tf: typeof tf }).tf = tf;

/** One model's weights file (models/<file>.json), as written by export_weights.py. */
export interface Weights {
  hidden: number;
  hclip: number;
  arch: string;
  fire: number;
  budget: number;
  iter: number;
  source: string;
}

export interface InkModel {
  C: number;
  setGrid(H: number, W: number, torus?: boolean): void;
  step(ink: tf.Tensor4D, h: tf.Tensor4D, fire: tf.Tensor4D | null): { ink: tf.Tensor4D; h: tf.Tensor4D };
}

export const InkNCA = (window as unknown as {
  InkNCA: (new (w: Weights) => InkModel) & { activity(ink: tf.Tensor4D, h: tf.Tensor4D): tf.Tensor1D };
}).InkNCA;
