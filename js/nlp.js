// nlp.js — Koreksi noisy-channel + normalisasi kata baku (padanan nlp_corrector.py).
//
//   kata* = argmax_w [ log P(huruf teramati | w) + lambda * log P(w) ]
//
// channel = probabilitas tiap huruf dari CNN (+ toleransi 1 huruf berlebih/terlewat),
// prior = frekuensi kata korpus. Kamus: lema KBBI + kata umum korpus + kata tambahan.

import { C } from "./config.js";

const AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const AMBIGU = new Set(["rubah"]);   // rubah (hewan) vs ubah -> tidak dinormalkan

export class Lexicon {
  static async load(fetchText) {
    const [kamus, tb, tambahan] = await Promise.all([
      fetchText(C.KAMUS), fetchText(C.TIDAK_BAKU), fetchText(C.KATA_TAMBAHAN).catch(() => ""),
    ]);
    return new Lexicon(kamus, tb, tambahan);
  }

  constructor(kamusText, tidakBakuText, tambahanText = "") {
    this.freq = new Map(); this.kbbi = new Set(); this.userWords = new Set(); this.tidakBaku = new Map();
    for (const line of kamusText.split("\n")) {
      if (!line || line[0] === "#") continue;
      const [w, c, k] = line.split("\t");
      this.freq.set(w, +c);
      if (k === "1") this.kbbi.add(w);
    }
    for (let line of tambahanText.split("\n")) {
      line = line.trim().toLowerCase();
      if (line && line[0] !== "#" && /^[a-z]+$/.test(line)) {
        this.userWords.add(line);
        this.freq.set(line, Math.max(this.freq.get(line) || 0, C.NLP_USER_WORD_FREQ));
      }
    }
    for (const line of tidakBakuText.split("\n").slice(1)) {
      const [a, b] = line.trim().split(",");
      if (a && b && !AMBIGU.has(a)) { this.tidakBaku.set(a, b); if (!this.freq.has(a)) this.freq.set(a, 0); }
    }
    let total = 0; for (const v of this.freq.values()) total += v;
    total += C.NLP_PRIOR_ALPHA * this.freq.size;
    const groups = new Map();
    for (const w of this.freq.keys()) { if (!groups.has(w.length)) groups.set(w.length, []); groups.get(w.length).push(w); }
    this.byLen = new Map();
    for (const [n, ws] of groups) {
      ws.sort();
      const codes = new Int8Array(ws.length * n), prior = new Float32Array(ws.length);
      ws.forEach((w, i) => {
        for (let j = 0; j < n; j++) codes[i * n + j] = w.charCodeAt(j) - 97;
        prior[i] = Math.log((this.freq.get(w) + C.NLP_PRIOR_ALPHA) / total);
      });
      this.byLen.set(n, { words: ws, codes, prior });
    }
  }

  has(w) { return this.freq.has(w.toLowerCase()); }
  status(w) {
    w = w.toLowerCase();
    if (this.tidakBaku.has(w)) return "TIDAK BAKU";
    if (this.kbbi.has(w)) return "BAKU";
    if (this.userWords.has(w)) return "KATA SENDIRI";
    if (this.freq.has(w)) return "DIKENAL";
    return "TIDAK DIKENAL";
  }
}

function topK(scores, k) {           // indeks k skor tertinggi
  const idx = Array.from(scores.keys());
  if (idx.length <= k) return idx;
  idx.sort((a, b) => scores[b] - scores[a]);
  return idx.slice(0, k);
}

export class WordCorrector {
  constructor(lex) { this.lex = lex; this.name = "Noisy-channel + KBBI"; }

  static logProbs(P) {
    const eps = C.NLP_CHANNEL_SMOOTHING;
    return P.map((row) => {
      const s = row.reduce((a, b) => a + b, 0);
      return Float64Array.from(row, (v) => Math.log((1 - eps) * (v / s) + eps / 26));
    });
  }

  scoreAll(LP) {
    const n = LP.length, lam = C.NLP_PRIOR_WEIGHT, edit = Math.log(C.NLP_EDIT_PROB), res = [];
    const add = (g, chan) => {
      const tot = new Float64Array(chan.length);
      for (let i = 0; i < chan.length; i++) tot[i] = chan[i] + lam * g.prior[i];
      for (const i of topK(tot, C.NLP_TOPK_INTERNAL)) res.push([tot[i], chan[i], g.words[i]]);
    };
    const g0 = this.lex.byLen.get(n);
    if (g0) {                                           // (1) substitusi
      const M = g0.words.length, chan = new Float64Array(M);
      for (let i = 0; i < M; i++) { let s = 0; for (let j = 0; j < n; j++) s += LP[j][g0.codes[i * n + j]]; chan[i] = s; }
      add(g0, chan);
    }
    if (n >= 3) {
      const gD = this.lex.byLen.get(n - 1);            // (2) satu huruf berlebih
      if (gD) {
        const m = n - 1, M = gD.words.length, best = new Float64Array(M).fill(-Infinity);
        for (let k = 0; k < n; k++) {
          const rows = LP.filter((_, r) => r !== k);
          for (let i = 0; i < M; i++) { let s = 0; for (let j = 0; j < m; j++) s += rows[j][gD.codes[i * m + j]]; if (s > best[i]) best[i] = s; }
        }
        add(gD, best.map((v) => v + edit));
      }
      const gI = this.lex.byLen.get(n + 1);            // (3) satu huruf terlewat
      if (gI) {
        const m = n + 1, M = gI.words.length, best = new Float64Array(M).fill(-Infinity);
        for (let k = 0; k < m; k++)
          for (let i = 0; i < M; i++) {
            let s = 0, r = 0;
            for (let j = 0; j < m; j++) { if (j === k) continue; s += LP[r++][gI.codes[i * m + j]]; }
            if (s > best[i]) best[i] = s;
          }
        add(gI, best.map((v) => v + edit));
      }
    }
    return res;
  }

  /** P: array n x 26 probabilitas huruf -> hasil koreksi */
  correctProbs(P) {
    const raw = P.map((row) => AZ[row.indexOf(Math.max(...row))]).join("");
    const LP = WordCorrector.logProbs(P.map((r) => Array.from(r)));
    const rawChan = LP.reduce((s, row) => s + Math.max(...row), 0);
    const scored = this.scoreAll(LP);
    if (!scored.length) return this.finish(raw, raw, [], "tidak ada kandidat");
    const best = new Map();
    for (const [s, ch, w] of scored) if (!best.has(w) || s > best.get(w)[0]) best.set(w, [s, ch]);
    const ranked = [...best.entries()].sort((a, b) => b[1][0] - a[1][0]).slice(0, C.NLP_TOPK);
    const mx = ranked[0][1][0];
    let z = 0; const ex = ranked.map(([, [s]]) => { const e = Math.exp(s - mx); z += e; return e; });
    const cands = ranked.map(([w], i) => [w.toUpperCase(), ex[i] / z]);

    const [topW, [topScore, topChan]] = ranked[0];
    const cost = rawChan - topChan;
    const rawKnown = this.lex.has(raw);
    if (rawKnown && topW !== raw.toLowerCase()) {
      const rawScore = best.has(raw.toLowerCase()) ? best.get(raw.toLowerCase())[0] : -Infinity;
      if (topScore - rawScore <= C.NLP_KEEP_MARGIN) return this.finish(raw, raw, cands, "");
    }
    if (!rawKnown && cost > C.NLP_MAX_CORRECTION_COST)
      return this.finish(raw, raw, cands, "dipertahankan (huruf terbaca yakin, tidak ada di kamus)");
    return this.finish(raw, topW.toUpperCase(), cands, "");
  }

  finish(raw, corrected, candidates, note) {
    let status = this.lex.status(corrected), final = corrected;
    if (status === "TIDAK BAKU") {
      final = this.lex.tidakBaku.get(corrected.toLowerCase()).toUpperCase();
      status = "DIBAKUKAN";
      note = (note ? note + "; " : "") + `${corrected} tidak baku -> ${final}`;
    } else if (corrected !== raw) note = (note ? note + "; " : "") + `dikoreksi dari ${raw}`;
    return { raw, corrected, final, status, isValid: this.lex.has(final), note, candidates };
  }

  correct(letters) {
    const raw = letters.map((p) => p.letter).join("");
    if (!letters.length || raw.includes("?"))
      return { raw, corrected: raw, final: raw, status: "-", isValid: null, note: "", candidates: [] };
    return this.correctProbs(letters.map((p) => Array.from(p.probs)));
  }

  suggest(letters) {
    if (letters.length < 2 || letters.some((p) => p.letter === "?")) return "";
    return this.correct(letters).final;
  }
}
