// Uji: korektor kata versi web harus memberi hasil yang sama dengan versi Python.
import fs from "node:fs";
import { Lexicon, WordCorrector } from "../js/nlp.js";
const rd = (p) => fs.readFileSync(new URL(p, import.meta.url), "utf8");
const t0 = performance.now();
const lex = new Lexicon(rd("../data/kamus.tsv"), rd("../data/kata_tidak_baku.csv"), rd("../data/kata_tambahan.txt"));
console.log(`Kamus: ${lex.freq.size.toLocaleString()} kata, dimuat ${(performance.now() - t0).toFixed(0)} ms`);
const cor = new WordCorrector(lex);
const fx = JSON.parse(rd("./fixture.json"));
let ok = 0;
for (const w of fx.words) {
  const t = performance.now(); const r = cor.correctProbs(w.probs); const ms = performance.now() - t;
  const same = r.raw === w.raw && r.final === w.final && r.status === w.status && r.candidates.slice(0, 3).map((c) => c[0]).join() === w.top.join();
  ok += same;
  console.log(`${same ? "SAMA " : "BEDA "} ${r.raw.padEnd(11)} -> ${r.final.padEnd(11)} ${r.status.padEnd(13)} ${ms.toFixed(1)} ms` + (same ? "" : `   | Python: ${w.final} ${w.status} ${w.top}`));
}
console.log(`${ok}/${fx.words.length} kata identik dengan Python`);
if (ok !== fx.words.length) process.exit(1);
