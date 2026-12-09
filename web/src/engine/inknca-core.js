// The rule in TensorFlow.js (channels last), the same as inknca/model.py.
// Needs a global `tf`; defines globalThis.InkNCA.
(function (root) {
  const DIRS = [[0, 0], [-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

  // Pad an NHWC tensor by one site on each side with the opposite edge (periodic boundary).
  function wrap1(t) {
    const [, H, W] = t.shape;
    const rows = tf.concat([t.slice([0, H - 1, 0, 0], [-1, 1, -1, -1]), t, t.slice([0, 0, 0, 0], [-1, 1, -1, -1])], 1);
    return tf.concat([rows.slice([0, 0, W - 1, 0], [-1, -1, 1, -1]), rows, rows.slice([0, 0, 0, 0], [-1, -1, 1, -1])], 2);
  }

  class InkNCA {
    constructor(W) {
      this.C = W.hidden;
      this.hclip = W.hclip;
      this.wdw = tf.tensor4d(W.dw.data, W.dw.shape);  // the fixed perception filters, applied to each channel
      this.w1 = tf.tensor4d(W.fc1.data, W.fc1.shape);
      this.w2 = tf.tensor4d(W.fc2.data, W.fc2.shape);
      // Gather kernel: new[y,x] = sum_d sent_d[y-dy, x-dx]  ->  K[1-dy, 1-dx, d, 0] = 1
      const k = new Float32Array(3 * 3 * 9);
      DIRS.forEach(([dy, dx], d) => { k[((1 - dy) * 3 + (1 - dx)) * 9 + d] = 1; });
      this.gather = tf.tensor4d(k, [3, 3, 9, 1]);
      this.keep = tf.oneHot(tf.tensor1d([0], 'int32'), 9).reshape([1, 1, 1, 9]);
      this.shape = null;
    }

    // torus: opposite edges are joined, so ink and perception wrap around instead of stopping at the border.
    setGrid(H, Wd, torus = false) {
      if (this.shape && this.shape[0] === H && this.shape[1] === Wd && this.torus === torus) return;
      this.masks = this.masks || new Map();  // one edge mask per grid shape (the app steps sub-windows)
      this.shape = [H, Wd];
      this.torus = torus;
      const key = H + 'x' + Wd + (torus ? 't' : '');
      if (this.masks.has(key)) { this.mask = this.masks.get(key); return; }
      const m = new Float32Array(H * Wd * 9);
      for (let y = 0; y < H; y++) for (let x = 0; x < Wd; x++) DIRS.forEach(([dy, dx], d) => {
        const ok = torus || (y + dy >= 0 && y + dy < H && x + dx >= 0 && x + dx < Wd);
        m[(y * Wd + x) * 9 + d] = ok ? 0 : -1e30;
      });
      this.mask = tf.tensor4d(m, [1, H, Wd, 9]);
      this.masks.set(key, this.mask);
    }

    // ink: [1,H,W,1], h: [1,H,W,C], fire: [1,H,W,1] float 0/1 or null. Returns {ink, h} (new tensors).
    step(ink, h, fire) {
      return tf.tidy(() => {
        const x = tf.concat([ink, tf.log1p(ink), h], 3);
        // 3x3 convolutions: zero padding on a bounded grid, wrap-around padding on a torus
        const pad = this.torus ? wrap1 : (t) => t, mode = this.torus ? 'valid' : 'same';
        const xp = pad(x);
        const z = tf.relu(tf.conv2d(tf.depthwiseConv2d(xp, this.wdw, 1, mode), this.w1, 1, 'valid'));
        const o = tf.conv2d(z, this.w2, 1, 'valid');
        let dh = o.slice([0, 0, 0, 0], [-1, -1, -1, this.C]);
        const logits = o.slice([0, 0, 0, this.C], [-1, -1, -1, 9]).add(this.mask);
        let fr = tf.softmax(logits);
        if (fire) {
          fr = fr.mul(fire).add(this.keep.mul(tf.sub(1, fire)));
          dh = dh.mul(fire);
        }
        const sent = ink.mul(fr);
        const newInk = tf.conv2d(pad(sent), this.gather, 1, mode);
        const newH = tf.clipByValue(h.add(dh), -this.hclip, this.hclip);
        return { ink: newInk, h: newH };
      });
    }

    // Where anything is happening: the largest ink or |memory| value in each row, then in each column ([H + W]).
    // The network has no biases, so a site whose 3x3 neighbourhood holds no ink and no memory stays exactly blank;
    // only the rows and columns that aren't blank need simulating.
    static activity(ink, h) {
      return tf.tidy(() => {
        const a = tf.maximum(ink, h.abs().max(3, true)).squeeze([0, 3]);
        return tf.concat([a.max(1), a.max(0)]);
      });
    }
  }
  root.InkNCA = InkNCA;
})(typeof window !== 'undefined' ? window : globalThis);
