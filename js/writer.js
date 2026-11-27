// writer.js — State machine inti (padanan writer.py).
//   IDLE -(telunjuk)-> MENULIS <-(dua jari)-> PENA NAIK
//   kepal -> kenali & simpan huruf | telapak -> koreksi kata + bacakan
//   jempol bawah -> undo | jempol atas -> kosongkan kanvas

import { C, G } from "./config.js";
import { StrokeCanvas } from "./canvas.js";
import { GestureDebouncer } from "./gesture.js";

export const S = { IDLE: "IDLE", WRITING: "MENULIS", PEN_UP: "PENA NAIK" };

export class AirWriter {
  constructor({ recognizer, corrector, speaker = null, onEvent = () => {} }) {
    Object.assign(this, { recognizer, corrector, speaker, onEvent });
    this.debouncer = new GestureDebouncer();
    this.canvas = new StrokeCanvas();
    this.letters = []; this.words = []; this.history = [];
    this.lastWord = null; this.lastWordT = 0; this.toast = null;
    this.suggestion = ""; this.state = S.IDLE; this.prevStable = G.NONE;
  }

  step(hand, t) {                        // t dalam detik
    const raw = hand.present ? hand.gesture : G.NONE;
    const [stable, changed] = this.debouncer.update(raw);
    if (stable === G.POINT && raw === G.POINT && hand.indexTip) this.canvas.addPoint(hand.indexTip, t);
    if (changed) {
      if (this.prevStable === G.POINT) this.canvas.endStroke(hand.present ? C.TRIM_TAIL_POINTS : 0);
      if (stable === G.FIST) this.commitLetter(t);
      else if (stable === G.PALM) { if (this.canvas.hasInk()) this.commitLetter(t); this.finalizeWord(t); }
      else if (stable === G.UNDO) this.undo(t);
      else if (stable === G.CLEAR) { this.canvas.clear(); this.say("Kanvas dikosongkan", t); }
      this.prevStable = stable;
    }
    this.state = stable === G.POINT ? S.WRITING : this.canvas.strokes.length ? S.PEN_UP : S.IDLE;
  }

  commitLetter(t) {
    this.canvas.endStroke();
    if (!this.canvas.hasInk()) { this.say("Belum ada coretan untuk disimpan", t, "warn"); this.canvas.clear(); return null; }
    const pred = this.recognizer.predict(this.canvas.toLetterImage());
    this.letters.push(pred);
    this.canvas.clear();
    this.suggestion = this.corrector.suggest(this.letters);
    if (pred.letter === "?") this.say(`Huruf ke-${this.letters.length} disimpan`, t, "ok");
    else {
      const alt = pred.topk(3).slice(1).map(([c, p]) => `${c} ${Math.round(p * 100)}%`).join(", ");
      this.say(`Huruf ${pred.letter} ${Math.round(pred.confidence * 100)}%  ·  alt: ${alt}`, t, pred.isUnsure ? "warn" : "ok");
    }
    this.onEvent("letter", pred);
    return pred;
  }

  finalizeWord(t) {
    if (!this.letters.length) { this.say("Belum ada huruf untuk dijadikan kata", t, "warn"); return null; }
    const res = this.corrector.correct(this.letters);
    this.history.push({ time: new Date(), res, letters: this.letters.slice() });
    this.words.push(res); this.lastWord = res; this.lastWordT = t;
    this.letters = []; this.suggestion = "";
    let spoken = false;
    if (this.speaker && C.TTS_SPEAK_STATUS.has(res.status)) spoken = this.speaker.speak(res.final);
    this.say(`Kata: ${res.final} [${res.status}]${spoken ? "  ·  dibacakan" : ""}`, t, "word");
    this.onEvent("word", res);
    return res;
  }

  undo(t) {
    if (this.canvas.strokes.length) { this.canvas.undoStroke(); this.say("Goresan terakhir dihapus", t, "warn"); }
    else if (this.letters.length) {
      const p = this.letters.pop(); this.suggestion = this.corrector.suggest(this.letters);
      this.say(`Huruf ${p.letter} dihapus`, t, "warn");
    } else this.say("Tidak ada yang bisa dihapus", t, "warn");
  }

  resetAll() { this.canvas.clear(); this.letters = []; this.words = []; this.lastWord = null; this.suggestion = ""; }
  currentWord() { return this.letters.map((p) => p.letter).join(""); }
  say(text, t, kind = "info") { this.toast = { text, t, kind }; }

  /** CSV riwayat — kolom sama dengan riwayat_kata.csv versi Python (evaluasi_nlp.py --riwayat) */
  historyCSV() {
    const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
    const rows = [["waktu", "mentah", "koreksi", "akhir", "status", "target", "top3_per_huruf", "probs_json"].join(",")];
    for (const h of this.history) {
      const top = h.letters.map((l) => l.topk(3).map(([c, p]) => `${c}${Math.round(p * 100)}%`).join("/")).join(" ");
      const probs = JSON.stringify(h.letters.map((l) => Array.from(l.probs, (v) => +v.toFixed(5))));
      const ts = h.time.toISOString().replace("T", " ").slice(0, 19);
      rows.push([ts, h.res.raw, h.res.corrected, h.res.final, h.res.status, "", top, probs].map(q).join(","));
    }
    return rows.join("\n") + "\n";
  }
}
