// Uji: preprocessing + CNN versi web harus sama dengan versi Python.
import fs from "node:fs";
import { strokesToEmnist } from "../js/canvas.js";
import { LetterCNN, ALPHABET } from "../js/cnn.js";

const fx = JSON.parse(fs.readFileSync(new URL("./fixture.json", import.meta.url)));
const model = new LetterCNN(JSON.parse(fs.readFileSync(new URL("../model/letter_cnn.json", import.meta.url))));
let maxPix = 0, meanPix = 0, maxProb = 0, sameTop = 0, sameTopPy = 0, t = 0;
for (const c of fx.letters) {
  const img = strokesToEmnist(c.strokes);
  let d = 0; for (let i = 0; i < 784; i++) { const e = Math.abs(img[i] - c.img[i]); maxPix = Math.max(maxPix, e); d += e; }
  meanPix += d / 784;
  // (a) CNN web pada citra PYTHON -> menguji runtime CNN saja
  const pPy = model.forward(Uint8Array.from(c.img));
  for (let i = 0; i < 26; i++) maxProb = Math.max(maxProb, Math.abs(pPy[i] - c.probs[i]));
  const am = (p) => p.indexOf(Math.max(...p));
  if (am(Array.from(pPy)) === am(c.probs)) sameTopPy++;
  // (b) alur web penuh: preprocessing web + CNN web
  const t0 = performance.now(); const pr = model.predict(img); t += performance.now() - t0;
  if (pr.letter === ALPHABET[am(c.probs)]) sameTop++;
}
const n = fx.letters.length;
console.log(`Preprocessing: selisih piksel rata-rata ${(meanPix / n).toFixed(2)}, maksimum ${maxPix} (skala 0-255)`);
console.log(`Runtime CNN  : selisih probabilitas maks ${maxProb.toExponential(2)} | huruf teratas sama ${sameTopPy}/${n}`);
console.log(`Alur penuh   : huruf teratas sama dengan Python ${sameTop}/${n} | ${(t / n).toFixed(2)} ms/huruf`);
if (sameTopPy !== n || maxProb > 1e-4) process.exit(1);
