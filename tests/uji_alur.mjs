// Uji alur penuh tanpa kamera: gestur simulasi -> huruf (CNN) -> kata (NLP).
import fs from "node:fs";
import { G } from "../js/config.js";
import { LetterCNN } from "../js/cnn.js";
import { Lexicon, WordCorrector } from "../js/nlp.js";
import { AirWriter } from "../js/writer.js";
import { TEMPLATES, rng, jitterStrokes } from "../js/templates.js";
const rd = (p) => fs.readFileSync(new URL(p, import.meta.url), "utf8");
const cnn = new LetterCNN(JSON.parse(rd("../model/letter_cnn.json")));
const cor = new WordCorrector(new Lexicon(rd("../data/kamus.tsv"), rd("../data/kata_tidak_baku.csv"), rd("../data/kata_tambahan.txt")));
const spoken = [];
const w = new AirWriter({ recognizer: cnn, corrector: cor, speaker: { speak: (t) => { spoken.push(t.toLowerCase()); return true; } } });
let t = 0;
const send = (g, n, pts) => { for (let i = 0; i < n; i++) { const tip = pts ? pts[Math.min(pts.length - 1, Math.floor((i * pts.length) / n))] : null; w.step({ present: true, gesture: g, score: 0.9, indexTip: tip, landmarks: [] }, t); t += 1 / 30; } };
const r = rng(7);
function tulis(word) {
  for (const ch of word) {
    for (const s of jitterStrokes(TEMPLATES[ch], r)) { const pts = s.map(([x, y]) => [Math.round(x + 500), Math.round(y + 150)]); send(G.POINT, Math.max(20, pts.length), pts); send(G.PEN_UP, 5); }
    send(G.FIST, 10);
  }
  send(G.PALM, 12);
  return w.lastWord;
}
let ok = true;
for (const [word, expect] of [["RUMAH", "RUMAH"], ["PRAKTEK", "PRAKTIK"], ["SEKOLAH", "SEKOLAH"], ["APOTIK", "APOTEK"]]) {
  const res = tulis(word);
  const pass = res.final === expect; ok &&= pass;
  console.log(`${pass ? "LULUS" : "GAGAL"}  ditulis ${word.padEnd(8)} -> terbaca ${res.raw.padEnd(8)} -> ${res.final.padEnd(8)} [${res.status}]`);
}
// kepal ditahan lama tidak boleh menambah huruf; kedipan 1 frame tidak memutus goresan
const garis = Array.from({ length: 30 }, (_, i) => [600 + i * 2, 200 + i * 4]);
send(G.POINT, 30, garis); const before = w.canvas.strokes.length;
send(G.NONE, 1); send(G.POINT, 5, [[650, 330]]);
ok &&= w.canvas.strokes.length === before;
send(G.FIST, 40); ok &&= w.letters.length === 1;
send(G.UNDO, 12); ok &&= w.letters.length === 0;
console.log(`Dibacakan: ${spoken.join(", ")}`);
console.log(`CSV riwayat: ${w.historyCSV().trim().split("\n").length - 1} baris`);
console.log(ok ? "SEMUA UJI ALUR LULUS" : "ADA UJI YANG GAGAL");
if (!ok) process.exit(1);
