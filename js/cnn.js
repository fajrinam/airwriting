// cnn.js — Menjalankan model CNN huruf (model/letter_cnn.json) di browser dengan
// JavaScript murni. Padanan cnn_numpy.py. Tata letak tensor: HWC (Float32Array).

export const ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

function b64ToBytes(b64) {
  if (typeof atob === "function") {
    const bin = atob(b64), u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  return new Uint8Array(Buffer.from(b64, "base64"));     // Node (untuk pengujian)
}

function decodeWeight(w) {
  const bytes = b64ToBytes(w.data);
  const n = w.shape.reduce((a, b) => a * b, 1);
  if (w.dtype === "int8") {
    const q = new Int8Array(bytes.buffer, bytes.byteOffset, n);
    const sb = b64ToBytes(w.scale);
    const s = new Float32Array(sb.buffer.slice(sb.byteOffset, sb.byteOffset + sb.byteLength));
    // skala per-kanal menempati sumbu-sumbu TERAKHIR bobot (keepdims), sehingga
    // indeks datar i memakai skala ke (i mod jumlah_skala)
    const period = s.length, out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = q[i] * s[i % period];
    return { shape: w.shape, data: out };
  }
  return { shape: w.shape, data: new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength)) };
}

const ACT = {
  linear: (x) => x, relu: (x) => { for (let i = 0; i < x.data.length; i++) if (x.data[i] < 0) x.data[i] = 0; return x; },
  softmax: (x) => {
    const d = x.data; let m = -Infinity, s = 0;
    for (const v of d) m = Math.max(m, v);
    for (let i = 0; i < d.length; i++) { d[i] = Math.exp(d[i] - m); s += d[i]; }
    for (let i = 0; i < d.length; i++) d[i] /= s;
    return x;
  },
};
const act = (x, name) => (ACT[name || "linear"] || ACT.linear)(x);

function padSame(n, k, s) { const o = Math.ceil(n / s); const p = Math.max((o - 1) * s + k - n, 0); return [Math.floor(p / 2), o]; }

// konvolusi umum: kernel (kh,kw,Cin,Cout)
function conv2d(x, k, b, strides, padding) {
  const [H, W, Ci] = x.shape, [kh, kw, , Co] = k.shape, [sh, sw] = strides;
  let ph = 0, pw = 0, Ho, Wo;
  if (padding === "same") { [ph, Ho] = padSame(H, kh, sh); [pw, Wo] = padSame(W, kw, sw); }
  else { Ho = Math.floor((H - kh) / sh) + 1; Wo = Math.floor((W - kw) / sw) + 1; }
  const out = new Float32Array(Ho * Wo * Co), xd = x.data, kd = k.data;
  for (let oy = 0; oy < Ho; oy++)
    for (let ox = 0; ox < Wo; ox++) {
      const o = (oy * Wo + ox) * Co;
      if (b) for (let f = 0; f < Co; f++) out[o + f] = b.data[f];
      for (let i = 0; i < kh; i++) {
        const iy = oy * sh + i - ph; if (iy < 0 || iy >= H) continue;
        for (let j = 0; j < kw; j++) {
          const ix = ox * sw + j - pw; if (ix < 0 || ix >= W) continue;
          const xo = (iy * W + ix) * Ci, ko = (i * kw + j) * Ci * Co;
          for (let c = 0; c < Ci; c++) {
            const v = xd[xo + c]; if (v === 0) continue;
            const kk = ko + c * Co;
            for (let f = 0; f < Co; f++) out[o + f] += v * kd[kk + f];
          }
        }
      }
    }
  return { shape: [Ho, Wo, Co], data: out };
}

// depthwise: kernel (kh,kw,C,M) -> C*M kanal
function depthwise(x, k, strides, padding) {
  const [H, W, Ci] = x.shape, [kh, kw, , M] = k.shape, [sh, sw] = strides;
  let ph = 0, pw = 0, Ho, Wo;
  if (padding === "same") { [ph, Ho] = padSame(H, kh, sh); [pw, Wo] = padSame(W, kw, sw); }
  else { Ho = Math.floor((H - kh) / sh) + 1; Wo = Math.floor((W - kw) / sw) + 1; }
  const Co = Ci * M, out = new Float32Array(Ho * Wo * Co), xd = x.data, kd = k.data;
  for (let oy = 0; oy < Ho; oy++)
    for (let ox = 0; ox < Wo; ox++) {
      const o = (oy * Wo + ox) * Co;
      for (let i = 0; i < kh; i++) {
        const iy = oy * sh + i - ph; if (iy < 0 || iy >= H) continue;
        for (let j = 0; j < kw; j++) {
          const ix = ox * sw + j - pw; if (ix < 0 || ix >= W) continue;
          const xo = (iy * W + ix) * Ci, ko = (i * kw + j) * Ci * M;
          for (let c = 0; c < Ci; c++) for (let m = 0; m < M; m++) out[o + c * M + m] += xd[xo + c] * kd[ko + c * M + m];
        }
      }
    }
  return { shape: [Ho, Wo, Co], data: out };
}

function pointwise(x, k, b) {          // 1x1: (1,1,Cin,Cout)
  const [H, W, Ci] = x.shape, Co = k.shape[3], out = new Float32Array(H * W * Co), kd = k.data;
  for (let p = 0; p < H * W; p++) {
    const o = p * Co, xo = p * Ci;
    if (b) for (let f = 0; f < Co; f++) out[o + f] = b.data[f];
    for (let c = 0; c < Ci; c++) { const v = x.data[xo + c]; if (v === 0) continue; const kk = c * Co; for (let f = 0; f < Co; f++) out[o + f] += v * kd[kk + f]; }
  }
  return { shape: [H, W, Co], data: out };
}

function addBias(x, b) { const C = b.data.length; for (let i = 0; i < x.data.length; i++) x.data[i] += b.data[i % C]; return x; }

function maxpool(x, pool, strides, padding) {
  const [H, W, Ci] = x.shape, [ph_, pw_] = pool, [sh, sw] = strides;
  let ph = 0, pw = 0, Ho, Wo;
  if (padding === "same") { [ph, Ho] = padSame(H, ph_, sh); [pw, Wo] = padSame(W, pw_, sw); }
  else { Ho = Math.floor((H - ph_) / sh) + 1; Wo = Math.floor((W - pw_) / sw) + 1; }
  const out = new Float32Array(Ho * Wo * Ci).fill(-Infinity);
  for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
    const o = (oy * Wo + ox) * Ci;
    for (let i = 0; i < ph_; i++) { const iy = oy * sh + i - ph; if (iy < 0 || iy >= H) continue;
      for (let j = 0; j < pw_; j++) { const ix = ox * sw + j - pw; if (ix < 0 || ix >= W) continue;
        const xo = (iy * W + ix) * Ci;
        for (let c = 0; c < Ci; c++) if (x.data[xo + c] > out[o + c]) out[o + c] = x.data[xo + c]; } }
  }
  return { shape: [Ho, Wo, Ci], data: out };
}

function dense(x, k, b) {
  const [Ni, No] = k.shape, out = new Float32Array(No);
  if (b) out.set(b.data);
  for (let i = 0; i < Ni; i++) { const v = x.data[i]; if (v === 0) continue; const ko = i * No; for (let f = 0; f < No; f++) out[f] += v * k.data[ko + f]; }
  return { shape: [No], data: out };
}

export class LetterCNN {
  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Gagal memuat model huruf (${res.status})`);
    return new LetterCNN(await res.json());
  }

  constructor(json) {
    this.spec = json.spec;
    this.meta = json.meta || {};
    this.w = {};
    for (const [k, v] of Object.entries(json.weights)) this.w[k] = decodeWeight(v);
    this.nParams = Object.values(this.w).reduce((n, v) => n + v.data.length, 0);
    const acc = this.meta.test_accuracy;
    this.name = `${this.meta.model_name || "CNN"} ${this.meta.quantization || ""}${acc ? ` (uji ${(acc * 100).toFixed(1)}%)` : ""}`;
  }

  W(i, j) { return this.w[`L${i}_${j}`]; }

  /** img28: Uint8Array(784) -> Float32Array(26) probabilitas */
  forward(img28) {
    let x = { shape: [28, 28, 1], data: Float32Array.from(img28, (v) => v / 255) };
    this.spec.forEach((L, i) => {
      switch (L.type) {
        case "InputLayer": case "Dropout": case "SpatialDropout2D": case "GaussianNoise": break;
        case "Conv2D": x = act(conv2d(x, this.W(i, 0), L.use_bias ? this.W(i, 1) : null, L.strides, L.padding), L.activation); break;
        case "DepthwiseConv2D": x = depthwise(x, this.W(i, 0), L.strides, L.padding); if (L.use_bias) addBias(x, this.W(i, 1)); x = act(x, L.activation); break;
        case "SeparableConv2D": x = pointwise(depthwise(x, this.W(i, 0), L.strides, L.padding), this.W(i, 1), L.use_bias ? this.W(i, 2) : null); x = act(x, L.activation); break;
        case "BatchNormalization": {
          let j = 0; const g = L.scale ? this.W(i, j++) : null, be = L.center ? this.W(i, j++) : null;
          const mu = this.W(i, j), va = this.W(i, j + 1), Cn = mu.data.length;
          for (let p = 0; p < x.data.length; p++) { const c = p % Cn; x.data[p] = (x.data[p] - mu.data[c]) / Math.sqrt(va.data[c] + L.epsilon) * (g ? g.data[c] : 1) + (be ? be.data[c] : 0); }
          break;
        }
        case "Activation": case "ReLU": case "Softmax": x = act(x, L.activation || L.type.toLowerCase()); break;
        case "MaxPooling2D": x = maxpool(x, L.pool_size, L.strides, L.padding); break;
        case "GlobalAveragePooling2D": {
          const [H, W_, Cn] = x.shape, out = new Float32Array(Cn);
          for (let p = 0; p < H * W_; p++) for (let c = 0; c < Cn; c++) out[c] += x.data[p * Cn + c];
          for (let c = 0; c < Cn; c++) out[c] /= H * W_;
          x = { shape: [Cn], data: out }; break;
        }
        case "Flatten": x = { shape: [x.data.length], data: x.data }; break;
        case "Dense": x = act(dense(x, this.W(i, 0), L.use_bias ? this.W(i, 1) : null), L.activation); break;
        default: throw new Error(`Layer tidak didukung: ${L.type}`);
      }
    });
    return x.data;
  }

  predict(img28) {
    const probs = this.forward(img28);
    let best = 0; for (let i = 1; i < 26; i++) if (probs[i] > probs[best]) best = i;
    return makePrediction(ALPHABET[best], probs[best], probs, img28);
  }
}

export function makePrediction(letter, confidence, probs, image, lowConf = 0.5) {
  return {
    letter, confidence, probs, image,
    get isUnsure() { return this.letter !== "?" && this.confidence < lowConf; },
    topk(k = 3) {
      return Array.from(this.probs.keys()).sort((a, b) => this.probs[b] - this.probs[a]).slice(0, k).map((i) => [ALPHABET[i], this.probs[i]]);
    },
  };
}

export class DummyRecognizer {
  constructor() { this.name = "Model huruf belum dimuat"; }
  predict(img28) { return makePrediction("?", 0, new Float32Array(26).fill(1 / 26), img28); }
}
