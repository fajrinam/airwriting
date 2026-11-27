// canvas.js — Coretan ujung telunjuk, penghalus One Euro Filter, dan konversi
// coretan menjadi citra 28x28 bergaya EMNIST (padanan canvas.py).
//
// Rasterisasi dibuat sendiri (bukan Canvas 2D) supaya hasilnya SAMA di semua
// browser dan sama dengan cv2.polylines + GaussianBlur + resize(INTER_AREA) di Python.

import { C } from "./config.js";

// ---------------------------------------------------------------- One Euro Filter
class LowPass {
  constructor() { this.y = null; }
  apply(x, a) { this.y = this.y === null ? x : a * x + (1 - a) * this.y; return this.y; }
}

export class OneEuroFilter {
  constructor(minCutoff = C.ONE_EURO_MIN_CUTOFF, beta = C.ONE_EURO_BETA, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff });
    this.reset();
  }
  reset() { this.fx = [new LowPass(), new LowPass()]; this.fdx = [new LowPass(), new LowPass()]; this.tPrev = null; this.xPrev = null; }
  static alpha(cutoff, dt) { const tau = 1 / (2 * Math.PI * cutoff); return 1 / (1 + tau / dt); }
  apply(x, t) {                     // x: [x, y], t: detik
    if (this.tPrev === null) {
      this.tPrev = t; this.xPrev = x;
      this.fdx.forEach((f) => f.apply(0, 1));
      return x.map((v, i) => this.fx[i].apply(v, 1));
    }
    const dt = Math.max(t - this.tPrev, 1e-3);
    const dx = x.map((v, i) => (v - this.xPrev[i]) / dt);
    const ad = OneEuroFilter.alpha(this.dCutoff, dt);
    const edx = dx.map((v, i) => this.fdx[i].apply(v, ad));
    const cutoff = this.minCutoff + this.beta * Math.hypot(edx[0], edx[1]);
    const a = OneEuroFilter.alpha(cutoff, dt);
    const y = x.map((v, i) => this.fx[i].apply(v, a));
    this.tPrev = t; this.xPrev = x;
    return y;
  }
}

// ---------------------------------------------------------------- kanvas coretan
export class StrokeCanvas {
  constructor() { this.strokes = []; this.current = null; this.filter = new OneEuroFilter(); }

  addPoint(pt, t) {
    const [fx, fy] = this.filter.apply([pt[0], pt[1]], t);
    const p = [Math.round(fx), Math.round(fy)];
    if (this.current === null) { this.current = [p]; this.strokes.push(this.current); return; }
    const last = this.current[this.current.length - 1];
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) >= C.MIN_POINT_DISTANCE) this.current.push(p);
  }

  endStroke(trimTail = 0) {
    if (this.current !== null) {
      if (trimTail && this.current.length > trimTail + 2) this.current.splice(-trimTail);
      if (this.current.length < 2) this.strokes.splice(this.strokes.indexOf(this.current), 1);
    }
    this.current = null;
    this.filter.reset();
  }

  get isDrawing() { return this.current !== null; }
  clear() { this.strokes = []; this.current = null; this.filter.reset(); }
  undoStroke() {
    if (!this.strokes.length) return false;
    this.strokes.pop(); this.current = null; this.filter.reset(); return true;
  }
  pointCount() { return this.strokes.reduce((n, s) => n + s.length, 0); }
  hasInk() { return this.pointCount() >= C.MIN_INK_POINTS; }
  bbox() {
    const pts = this.strokes.flat();
    if (!pts.length) return null;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
    return [x0, y0, x1, y1];
  }
  toLetterImage() { return strokesToEmnist(this.strokes); }
}

// ---------------------------------------------------------------- preprocessing
// Menggambar garis tebal ber-antialias berbasis jarak (meniru cv2.LINE_AA).
function rasterize(strokesPx, size, thick) {
  const img = new Float32Array(size * size);
  // +1 px: cv2.polylines(LINE_AA) menggambar garis tebal ~1 px lebih lebar dari thick/2
  // (dikalibrasi terhadap OpenCV, selisih rata-rata < 1/255)
  const r = thick / 2 + 1.0;
  const cover = (x, y, d) => {
    const c = Math.min(1, Math.max(0, r + 0.5 - d));
    const k = y * size + x;
    if (c > img[k]) img[k] = c;
  };
  for (const s of strokesPx) {
    if (s.length === 1) {
      const [cx, cy] = s[0], rr = Math.floor(thick / 2);
      for (let y = Math.max(0, cy - rr - 1); y <= Math.min(size - 1, cy + rr + 1); y++)
        for (let x = Math.max(0, cx - rr - 1); x <= Math.min(size - 1, cx + rr + 1); x++)
          cover(x, y, Math.hypot(x - cx, y - cy) - (rr - r));
      continue;
    }
    for (let i = 1; i < s.length; i++) {
      const [ax, ay] = s[i - 1], [bx, by] = s[i];
      const vx = bx - ax, vy = by - ay, L2 = vx * vx + vy * vy;
      const xa = Math.max(0, Math.floor(Math.min(ax, bx) - r - 1)), xb = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + r + 1));
      const ya = Math.max(0, Math.floor(Math.min(ay, by) - r - 1)), yb = Math.min(size - 1, Math.ceil(Math.max(ay, by) + r + 1));
      for (let y = ya; y <= yb; y++)
        for (let x = xa; x <= xb; x++) {
          let t = L2 ? ((x - ax) * vx + (y - ay) * vy) / L2 : 0;
          t = Math.max(0, Math.min(1, t));
          cover(x, y, Math.hypot(x - (ax + t * vx), y - (ay + t * vy)));
        }
    }
  }
  for (let i = 0; i < img.length; i++) img[i] = Math.round(img[i] * 255);
  return img;
}

function gaussianKernel(sigma) {             // ukuran kernel seperti cv2 untuk uint8
  let k = Math.round(sigma * 3 * 2 + 1) | 1;
  const half = (k - 1) / 2, w = [];
  let sum = 0;
  for (let i = 0; i < k; i++) { const v = Math.exp(-((i - half) ** 2) / (2 * sigma * sigma)); w.push(v); sum += v; }
  return w.map((v) => v / sum);
}

function reflect101(i, n) { while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; }

function gaussianBlur(src, size, sigma) {
  const k = gaussianKernel(sigma), h = (k.length - 1) / 2;
  const tmp = new Float32Array(size * size), out = new Float32Array(size * size);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      let s = 0;
      for (let j = -h; j <= h; j++) s += k[j + h] * src[y * size + reflect101(x + j, size)];
      tmp[y * size + x] = s;
    }
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      let s = 0;
      for (let j = -h; j <= h; j++) s += k[j + h] * tmp[reflect101(y + j, size) * size + x];
      out[y * size + x] = Math.round(s);
    }
  return out;
}

function areaTable(src, dst) {              // bobot INTER_AREA (penurunan resolusi)
  const scale = src / dst, tab = [];
  for (let d = 0; d < dst; d++) {
    const f0 = d * scale, f1 = f0 + scale, items = [];
    for (let s = Math.floor(f0); s < Math.min(src, Math.ceil(f1)); s++) {
      const w = Math.min(f1, s + 1) - Math.max(f0, s);
      if (w > 1e-9) items.push([s, w / scale]);
    }
    tab.push(items);
  }
  return tab;
}

function resizeArea(src, sIn, sOut) {
  const tab = areaTable(sIn, sOut);
  const tmp = new Float32Array(sIn * sOut), out = new Float32Array(sOut * sOut);
  for (let y = 0; y < sIn; y++)
    for (let dx = 0; dx < sOut; dx++) {
      let v = 0; for (const [s, w] of tab[dx]) v += src[y * sIn + s] * w;
      tmp[y * sOut + dx] = v;
    }
  for (let dy = 0; dy < sOut; dy++)
    for (let x = 0; x < sOut; x++) {
      let v = 0; for (const [s, w] of tab[dy]) v += tmp[s * sOut + x] * w;
      out[dy * sOut + x] = Math.round(v);
    }
  return out;
}

/** Coretan (koordinat kamera) -> Uint8Array 28x28 putih di atas hitam, atau null. */
export function strokesToEmnist(strokes, size = C.LETTER_IMG_SIZE, render = C.LETTER_RENDER_SIZE) {
  const pts = strokes.flat();
  if (pts.length < 2) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  const span = Math.max(x1 - x0, y1 - y0, 1);
  const thick = Math.max(2, Math.floor(render * C.LETTER_STROKE_RATIO));
  const margin = (render * 2) / size;
  const scale = (render - 2 * margin - thick) / span;
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const sp = strokes.filter((s) => s.length).map((s) =>
    s.map(([x, y]) => [Math.round((x - cx) * scale + render / 2), Math.round((y - cy) * scale + render / 2)]));
  let img = rasterize(sp, render, thick);
  img = gaussianBlur(img, render, (render / size) * 0.5);
  const small = resizeArea(img, render, size);
  let mn = Infinity, mx = -Infinity;
  for (const v of small) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
  const out = new Uint8Array(size * size);
  const a = mx > mn ? 255 / (mx - mn) : 0;
  for (let i = 0; i < small.length; i++) out[i] = Math.max(0, Math.min(255, Math.round((small[i] - mn) * a)));
  return out;
}
