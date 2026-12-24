/* 2倍 AI 超解像（Real-ESRGAN Compact 構造・TensorFlow.js）
   ・重みは float16 の1ファイル（約1.2MB。tools/export_compact2x.py で作成）
   ・畳み込み18層なので、出力の1点が見る範囲は元画像の上下左右 18px だけ。
     タイルのまわりを 18px 余分に計算して捨てれば、1枚で計算した時と同じ結果になる（継ぎ目が出ない・混ぜる必要もない）
   ・結果はタイルごとにそのままキャンバスへ書くので、画像全体の作業用メモリを持たない */
(function (root) {
  'use strict';
  const CH = 64, BODY = 16, PAD = BODY + 2;

  function f16to32(u) {                       // float16 → float32（表引き不要の素直な変換）
    const out = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      out[i] = e ? s * Math.pow(2, e - 15) * (1 + m / 1024) : s * Math.pow(2, -14) * (m / 1024);
    }
    return out;
  }
  const aborted = () => { const e = new Error('Aborted'); e.name = 'AbortError'; return e; };

  class CompactUpscaler {
    constructor(o) { this.url = o.url; this.core = o.tile || 256; this.w = null; this._loading = null; }

    warmup() {
      if (this.w) return Promise.resolve();
      return this._loading || (this._loading = (async () => {
        const r = await fetch(this.url);
        if (!r.ok) throw new Error('超解像モデルを読み込めません: ' + r.status);
        const f = f16to32(new Uint16Array(await r.arrayBuffer()));
        const w = []; let p = 0;
        const take = shape => { const n = shape.reduce((a, b) => a * b, 1); if (p + n > f.length) throw new Error('超解像モデルが壊れています'); const t = tf.tensor(f.subarray(p, p + n), shape, 'float32'); p += n; return t; };
        for (let i = 0; i < BODY + 2; i++) {
          const last = i === BODY + 1;
          w.push({ k: take([3, 3, i ? CH : 3, last ? 12 : CH]), b: take([last ? 12 : CH]), a: last ? null : take([1, 1, CH]) });
        }
        if (p !== f.length) throw new Error('超解像モデルの大きさが合いません');
        this.w = w;
      })().finally(() => { this._loading = null; }));
    }
    dispose() { for (const l of this.w || []) { l.k.dispose(); l.b.dispose(); if (l.a) l.a.dispose(); } this.w = null; }

    // x: [1,h,w,3]（0〜1）→ [2h,2w,3]（0〜255 の整数）
    _net(x) {
      return tf.tidy(() => {
        let y = x;
        for (const l of this.w) y = l.a
          ? tf.fused.conv2d({ x: y, filter: l.k, strides: 1, pad: 'same', bias: l.b, activation: 'prelu', preluActivationWeights: l.a })
          : tf.fused.conv2d({ x: y, filter: l.k, strides: 1, pad: 'same', bias: l.b, activation: 'linear' });
        y = tf.depthToSpace(tf.add(y, tf.tile(x, [1, 1, 1, 4])), 2);   // 元の画素（最近傍で2倍）に差分を足す
        return y;
      });
    }

    // imageData → 2倍の canvas。opt: { signal, onProgress(0〜100), canvas }
    async upscaleToCanvas(im, opt) {
      opt = opt || {};
      const chk = () => { if (opt.signal && opt.signal.aborted) throw aborted(); };
      await this.warmup(); chk();
      const W = im.width, H = im.height, C = this.core, src = im.data;
      const cv = opt.canvas || document.createElement('canvas'); cv.width = W * 2; cv.height = H * 2;
      const ctx = cv.getContext('2d', { willReadFrequently: true });
      const nx = Math.ceil(W / C), ny = Math.ceil(H / C), total = nx * ny; let done = 0;
      if (opt.onProgress) opt.onProgress(0);
      for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) {
        chk();
        // 中身 [x0,x1)×[y0,y1) と、まわりの余白込み [ax,bx)×[ay,by)（画像の端では余白なし＝1枚で計算した時と同じ扱い）
        const x0 = tx * C, y0 = ty * C, x1 = Math.min(W, x0 + C), y1 = Math.min(H, y0 + C);
        const ax = Math.max(0, x0 - PAD), ay = Math.max(0, y0 - PAD), bx = Math.min(W, x1 + PAD), by = Math.min(H, y1 + PAD), tw = bx - ax, th = by - ay;
        const buf = new Float32Array(tw * th * 3);
        for (let y = 0, d = 0; y < th; y++) for (let x = 0, s = ((ay + y) * W + ax) * 4; x < tw; x++, s += 4) { buf[d++] = src[s] / 255; buf[d++] = src[s + 1] / 255; buf[d++] = src[s + 2] / 255; }
        const cw = (x1 - x0) * 2, ch = (y1 - y0) * 2;
        const out = tf.tidy(() => {
          const y = this._net(tf.tensor4d(buf, [1, th, tw, 3]));
          return tf.slice(y, [0, (y0 - ay) * 2, (x0 - ax) * 2, 0], [1, ch, cw, 3]);
        });
        let v; try { v = await out.data(); } finally { out.dispose(); }
        chk();
        const img = ctx.createImageData(cw, ch), o = img.data;         // Uint8Clamped なので範囲外は自動で丸まる
        for (let i = 0, j = 0; j < v.length; i += 4, j += 3) { o[i] = v[j] * 255; o[i + 1] = v[j + 1] * 255; o[i + 2] = v[j + 2] * 255; o[i + 3] = 255; }
        ctx.putImageData(img, x0 * 2, y0 * 2);
        done++; if (opt.onProgress) opt.onProgress(done / total * 100);
      }
      return cv;
    }
  }
  CompactUpscaler.PAD = PAD;
  root.CompactUpscaler = CompactUpscaler;
  if (typeof module !== 'undefined' && module.exports) module.exports = CompactUpscaler;
})(typeof globalThis !== 'undefined' ? globalThis : this);
