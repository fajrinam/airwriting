// app.js — Menyatukan semua bagian: kamera, gestur, coretan, CNN, NLP, suara, tampilan.

import { C, G } from "./config.js";
import { LetterCNN, DummyRecognizer } from "./cnn.js";
import { Lexicon, WordCorrector } from "./nlp.js";
import { GestureDetector, emptyHand } from "./gesture.js";
import { AirWriter, S } from "./writer.js";
import { Speaker } from "./tts.js";
import { TEMPLATES, rng, jitterStrokes } from "./templates.js";

const $ = (id) => document.getElementById(id);
const IC = { point: "", two: "", fist: "", palm: "", down: "", up: "",
  vol: "", vol2: "", volOff: "", spark: "" };
const GUI = {
  [G.POINT]: ["point", "Telunjuk", "#5dcaa5", "menulis"], [G.PEN_UP]: ["two", "Dua jari", "#ef9f27", "pena naik"],
  [G.FIST]: ["fist", "Kepal", "#afa9ec", "simpan huruf"], [G.PALM]: ["palm", "Telapak", "#85b7eb", "selesai kata"],
  [G.UNDO]: ["down", "Jempol bawah", "#f0997b", "hapus / undo"], [G.CLEAR]: ["up", "Jempol atas", "#a1a8b3", "bersihkan"],
};
const STATUS_SLUG = { BAKU: "BAKU", DIBAKUKAN: "DIBAKUKAN", "KATA SENDIRI": "SENDIRI", DIKENAL: "DIKENAL", "TIDAK DIKENAL": "TIDAK" };

const view = $("view"), ctx = view.getContext("2d"), video = $("video");
let writer, detector = null, speaker, mode = "idle", fps = 0, lastFrameT = 0, lastVideoTime = -1, hand = emptyHand();
let showLegend = true, demo = null;

const fetchText = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.text(); };
const setText = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const status = (msg) => setText($("introStatus"), msg);

// ================================================================ inisialisasi
async function init() {
  speaker = new Speaker();
  status("Memuat model huruf dan kamus kata ...");
  let recognizer, corrector;
  try {
    const [cnn, lex] = await Promise.all([LetterCNN.load(C.LETTER_MODEL), Lexicon.load(fetchText)]);
    recognizer = cnn; corrector = new WordCorrector(lex);
    $("footer").textContent = `Model huruf: ${cnn.name} · ${cnn.nParams.toLocaleString("id")} bobot · kamus ${lex.freq.size.toLocaleString("id")} kata`;
  } catch (e) {
    console.error(e); recognizer = new DummyRecognizer();
    corrector = { correct: (ls) => ({ raw: ls.map((l) => l.letter).join(""), corrected: "", final: ls.map((l) => l.letter).join(""), status: "-", note: "", candidates: [] }), suggest: () => "" };
    status("Gagal memuat model/kamus. Jalankan lewat server web (lihat README), bukan dengan membuka file langsung.");
  }
  writer = new AirWriter({ recognizer, corrector, speaker, onEvent });
  buildLegend();
  $("demoBtn").disabled = false;
  status("Siap. Pilih \"Mulai kamera\" atau coba mode demo.");
  GestureDetector.create((m) => { if (mode === "idle") status(m); })
    .then((d) => { detector = d; if (mode === "idle") status(`Siap (MediaPipe ${d.delegate}).`); })
    .catch((e) => { console.error(e); status("MediaPipe gagal dimuat: " + e.message); });
  requestAnimationFrame(loop);
  const q = new URLSearchParams(location.search);       // ?demo  atau  ?kamera  -> mulai otomatis
  if (q.has("demo")) startDemo(); else if (q.has("kamera")) startCamera();
  window.airwriting = { get writer() { return writer; }, get detector() { return detector; }, get mode() { return mode; }, get hand() { return hand; } };
}

async function startCamera() {
  $("startBtn").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Browser tidak mendukung kamera, atau halaman tidak dibuka lewat HTTPS/localhost.");
    status("Meminta izin kamera ...");
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: C.CAMERA_WIDTH }, height: { ideal: C.CAMERA_HEIGHT }, facingMode: "user" }, audio: false });
    video.srcObject = stream; await video.play();
    while (!detector) { status("Menunggu model gestur selesai dimuat ..."); await new Promise((r) => setTimeout(r, 300)); }
    resizeTo(video.videoWidth, video.videoHeight);
    stopDemo(); mode = "camera"; $("intro").classList.add("hidden");
    writer.say("Kamera aktif. Tegakkan telunjuk untuk mulai menulis", now(), "ok");
  } catch (e) {
    console.error(e); $("startBtn").disabled = false;
    status(e.name === "NotAllowedError" ? "Izin kamera ditolak. Izinkan akses kamera di pengaturan browser, lalu coba lagi." : "Kamera gagal dibuka: " + e.message);
  }
}

function resizeTo(w, h) { view.width = w; view.height = h; $("viewport").style.aspectRatio = `${w} / ${h}`; }
const now = () => performance.now() / 1000;

// ================================================================ loop utama
function loop(ts) {
  requestAnimationFrame(loop);
  if (!writer) return;
  const t = ts / 1000;
  let newFrame = false;
  if (mode === "camera" && detector && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    hand = detector.process(video, ts, view.width, view.height, true);
    newFrame = true;
  } else if (mode === "demo") { hand = demo.next(); newFrame = true; }
  if (newFrame) {
    writer.step(hand, t);
    if (lastFrameT) fps = 0.9 * fps + 0.1 * (1 / Math.max(t - lastFrameT, 1e-3));
    lastFrameT = t;
  }
  draw(t);
  updateUI(t);
}

// ================================================================ canvas: video, coretan, kursor
function draw(t) {
  const W = view.width, H = view.height;
  if (mode === "camera") {
    ctx.save(); ctx.scale(-1, 1); ctx.drawImage(video, -W, 0, W, H); ctx.restore();
  } else {
    const g = ctx.createLinearGradient(0, 0, W, H); g.addColorStop(0, "#2a3340"); g.addColorStop(1, "#1a1d24");
    ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(255,255,255,.035)"; ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  }
  const k = W / 1280;
  if (hand.present && hand.landmarks.length) drawHand(hand.landmarks, k);
  drawInk(writer.canvas.strokes, k);
  const bb = writer.canvas.bbox(); if (bb) drawCorners(bb, k);
  drawCursor(t, k);
}

const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function drawHand(lm, k) {
  ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = 1.5 * k; ctx.beginPath();
  for (const [a, b] of BONES) { ctx.moveTo(...lm[a]); ctx.lineTo(...lm[b]); }
  ctx.stroke();
  ctx.fillStyle = "rgba(255,255,255,.6)";
  for (const p of lm) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.5 * k, 0, 7); ctx.fill(); }
}

function drawInk(strokes, k) {
  const pts = strokes.flat(); if (pts.length < 2) return;
  const bb = writer.canvas.bbox();
  const grad = ctx.createLinearGradient(bb[0], bb[1], bb[2] + 1, bb[3] + 1);
  grad.addColorStop(0, "#5dcaa5"); grad.addColorStop(1, "#afa9ec");
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  const path = () => { ctx.beginPath(); for (const s of strokes) { if (!s.length) continue; ctx.moveTo(...s[0]); for (const p of s) ctx.lineTo(...p); } };
  ctx.save(); ctx.shadowColor = "rgba(120,170,230,.9)"; ctx.shadowBlur = 22 * k; ctx.strokeStyle = "rgba(150,190,220,.45)";
  ctx.lineWidth = (C.INK_THICKNESS + 8) * k; path(); ctx.stroke(); ctx.restore();
  ctx.strokeStyle = grad; ctx.lineWidth = C.INK_THICKNESS * k; path(); ctx.stroke();
}

function drawCorners([x0, y0, x1, y1], k) {
  const p = 18 * k, L = 18 * k; x0 -= p; y0 -= p; x1 += p; y1 += p;
  ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.lineWidth = 2 * k; ctx.lineCap = "round"; ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    ctx.moveTo(cx + dx * L, cy); ctx.lineTo(cx, cy); ctx.lineTo(cx, cy + dy * L);
  }
  ctx.stroke();
}

function drawCursor(t, k) {
  if (!hand.present || !hand.indexTip) return;
  const [x, y] = hand.indexTip;
  if (writer.state === S.WRITING) {
    ctx.fillStyle = "#5dcaa5"; ctx.beginPath(); ctx.arc(x, y, 8 * k, 0, 7); ctx.fill();
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2 * k; ctx.beginPath(); ctx.arc(x, y, 13 * k, 0, 7); ctx.stroke();
  } else {
    ctx.strokeStyle = writer.canvas.strokes.length ? "#ef9f27" : "#a1a8b3"; ctx.lineWidth = 2 * k;
    ctx.beginPath(); ctx.arc(x, y, 10 * k, 0, 7); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, 3 * k, 0, 7); ctx.fill();
  }
  // cincin progres gestur yang sedang ditahan
  const prog = writer.debouncer.progress(), cand = writer.debouncer.candidate;
  if (prog > 0 && GUI[cand] && cand !== G.POINT) {
    const [icon, , col] = GUI[cand], R = 30 * k;
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(255,255,255,.25)"; ctx.lineWidth = 4 * k; ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.stroke();
    ctx.strokeStyle = col; ctx.lineWidth = 5 * k; ctx.beginPath(); ctx.arc(x, y, R, -Math.PI / 2, -Math.PI / 2 + prog * 2 * Math.PI); ctx.stroke();
    const bx = x + R + 28 * k, by = y - R - 6 * k;
    ctx.fillStyle = "rgba(18,20,26,.8)"; ctx.beginPath(); ctx.arc(bx, by, 20 * k, 0, 7); ctx.fill();
    ctx.strokeStyle = col; ctx.lineWidth = 1.5 * k; ctx.stroke();
    ctx.fillStyle = col; ctx.font = `${22 * k}px tabler`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(IC[icon], bx, by + 1);
  }
}

// ================================================================ panel (DOM)
let lastLettersKey = "", lastToastT = -1, lastHistKey = "";
function updateUI(t) {
  const st = writer.state;
  const [label, cls] = st === S.WRITING ? ["Menulis", "writing"] : st === S.PEN_UP ? ["Pena naik", "penup"] : ["Siap", ""];
  setText($("stateText"), label); $("stateDot").className = "dot " + cls;
  setText($("stateBadge"), label); $("stateBadge").className = "badge-state " + cls;
  $("noHandPill").classList.toggle("hidden", mode !== "camera" || hand.present);
  $("demoPill").classList.toggle("hidden", mode !== "demo");
  setText($("fpsPill"), mode === "idle" ? "-- fps" : `${Math.round(fps)} fps`);

  const g = writer.debouncer.stable, gi = GUI[g];
  setText($("gestureIcon"), gi ? IC[gi[0]] : ""); $("gestureIcon").style.color = gi ? gi[2] : "";
  setText($("gestureLabel"), gi ? gi[1] : "Tidak ada gestur");
  setText($("gestureSrc"), hand.present && hand.source !== "-" ? `deteksi ${hand.source} ${hand.score ? hand.score.toFixed(2) : ""}` : "deteksi -");
  if (showLegend) for (const el of $("legend").children) el.classList.toggle("active", el.dataset.g === g);

  // suara
  const sp = speaker, sb = $("soundBtn");
  sb.className = "pill icon-btn " + (sp.enabled ? "on" : "off") + (sp.speaking ? " speaking" : "");
  setText($("soundIcon"), !sp.enabled ? IC.volOff : sp.speaking ? IC.vol2 : IC.vol);
  $("speaker").className = "speaker" + (sp.speaking ? " on" : !sp.enabled ? " off" : "");

  // notifikasi
  const toast = writer.toast, te = $("toast");
  if (toast && toast.t !== lastToastT) {
    lastToastT = toast.t; te.textContent = toast.text; te.className = `toast ${toast.kind}`;
    void te.offsetWidth; te.classList.add("enter");
  }
  te.classList.toggle("hidden", !toast || t - toast.t > 2.6);
  te.style.opacity = toast ? Math.min(1, (2.6 - (t - toast.t)) / 0.5) : 0;

  // huruf disusun (bilah HUD + sidebar)
  const key = writer.letters.map((l) => l.letter + l.confidence.toFixed(2)).join() + "|" + writer.suggestion;
  if (key !== lastLettersKey) { lastLettersKey = key; renderLetters(); }
  const hk = writer.words.length + (writer.lastWord ? writer.lastWord.final : "");
  if (hk !== lastHistKey) { lastHistKey = hk; renderHistory(); }
}

function renderLetters() {
  const comp = $("compose"), chips = $("letterChips"), L = writer.letters;
  comp.innerHTML = ""; chips.innerHTML = "";
  if (!L.length) {
    for (const [ic, txt] of [["point", "tulis"], ["two", "angkat pena"], ["fist", "simpan huruf"], ["palm", "selesai kata"]])
      comp.insertAdjacentHTML("beforeend", `<span class="hint"><span class="ic">${IC[ic]}</span>${txt}</span>`);
    chips.innerHTML = `<span class="muted small">Kepalkan tangan untuk menyimpan huruf</span>`;
  }
  L.slice(-12).forEach((p) => {
    const d = document.createElement("div"); d.className = "lchip" + (p.isUnsure ? " unsure" : "");
    d.innerHTML = `${p.letter}<i style="width:${Math.round(28 * p.confidence)}px"></i>`; comp.appendChild(d);
    const th = document.createElement("div"); th.className = "lthumb" + (p.isUnsure ? " unsure" : "");
    const cv = document.createElement("canvas"); cv.width = cv.height = 28;
    const id = cv.getContext("2d").createImageData(28, 28);
    p.image.forEach((v, i) => { id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255; });
    cv.getContext("2d").putImageData(id, 0, 0);
    th.appendChild(cv);
    th.insertAdjacentHTML("beforeend", `<span>${p.letter}${p.letter !== "?" ? `<small>${Math.round(p.confidence * 100)}%</small>` : ""}</span>`);
    chips.appendChild(th);
  });
  const sug = writer.suggestion && writer.suggestion !== writer.currentWord() ? writer.suggestion : "";
  if (sug && L.length) comp.insertAdjacentHTML("beforeend", `<span class="sug"><span class="ic">${IC.spark}</span>saran: ${sug}</span>`);
  $("suggest").classList.toggle("hidden", !sug); setText($("suggestText"), sug ? `Saran kata: ${sug}` : "");
}

function renderHistory() {
  const h = $("history"); h.innerHTML = "";
  if (!writer.words.length) { h.innerHTML = `<span class="muted small">Belum ada kata</span>`; return; }
  writer.words.slice(-10).reverse().forEach((r) => {
    const s = document.createElement("span");
    s.className = "hchip " + (r.status === "BAKU" || r.status === "DIBAKUKAN" ? r.status : "other");
    s.textContent = r.final; s.title = `${r.status}${r.note ? " · " + r.note : ""}`; h.appendChild(s);
  });
}

function onEvent(type, res) {
  if (type !== "word") return;
  const wf = $("wordFinal");
  wf.textContent = res.final; wf.classList.remove("enter"); void wf.offsetWidth; wf.classList.add("enter");
  const card = $("wordCard"); card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
  const b = $("wordStatus"); b.textContent = res.status; b.className = "badge " + (STATUS_SLUG[res.status] || "");
  const trail = [res.raw, ...(res.corrected !== res.raw ? [res.corrected] : []), ...(res.final !== res.corrected ? [res.final] : [])];
  $("wordTrail").textContent = trail.length > 1 ? "terbaca " + trail.join(" › ") : "tanpa koreksi";
}

function buildLegend() {
  const lg = $("legend"); lg.innerHTML = "";
  for (const [g, [ic, , col, desc]] of Object.entries(GUI))
    lg.insertAdjacentHTML("beforeend", `<div data-g="${g}"><span class="ic" style="color:${col}">${IC[ic]}</span>${desc}</div>`);
  renderLetters();
}

// ================================================================ mode demo (tanpa kamera)
function fakeHand(tip, g) {          // kerangka tangan tiruan agar demo terlihat hidup
  const [x, y] = tip, base = [[0,230],[-40,200],[-70,165],[-90,130],[-105,100],[-25,120],[-12,70],[-5,35],[0,0],[10,125],[25,95],[30,115],[28,135],[32,135],[45,108],[48,128],[45,148],[52,150],[62,128],[63,145],[60,162]];
  if (g === G.FIST) base.splice(5, 4, [-25,120],[-10,95],[0,110],[2,130]);
  if (g === G.PEN_UP || g === G.PALM) base.splice(9, 4, [10,125],[16,70],[20,35],[22,2]);
  if (g === G.PALM) { base.splice(13, 4, [32,135],[45,80],[52,48],[57,18]); base.splice(17, 4, [52,150],[70,105],[80,80],[88,58]); }
  return base.map(([dx, dy]) => [x + dx, y + dy]);
}

function* demoScript() {
  const W = view.width, H = view.height, r = rng(11);
  const words = ["RUMAH", "PRAKTEK", "BELAJAR", "APOTIK", "SEKOLAH", "KOMPUTER"];
  let pos = [W * 0.5, H * 0.45];
  const frame = (g, tip) => { pos = tip; return { present: true, gesture: g, score: 0.95, source: "demo", indexTip: [Math.round(tip[0]), Math.round(tip[1])], landmarks: fakeHand(tip, g) }; };
  const move = function* (g, to, n) { const from = pos.slice(); for (let i = 1; i <= n; i++) yield frame(g, [from[0] + (to[0] - from[0]) * i / n, from[1] + (to[1] - from[1]) * i / n]); };
  for (let wi = 0; ; wi = (wi + 1) % words.length) {
    for (const ch of words[wi]) {
      const ox = W * 0.5 - 150, oy = H * 0.3;
      for (const s of jitterStrokes(TEMPLATES[ch], r)) {
        const pts = s.map(([x, y]) => [x + ox, y + oy]);
        yield* move(G.PEN_UP, pts[0], 10);
        for (let i = 0; i < 3; i++) yield frame(G.POINT, pts[0]);
        for (let i = 0; i < pts.length; i += 2) yield frame(G.POINT, pts[i]);
      }
      yield* move(G.PEN_UP, [pos[0] + 40, pos[1] + 20], 6);
      for (let i = 0; i < 16; i++) yield frame(G.FIST, pos);
      for (let i = 0; i < 6; i++) yield frame(G.PEN_UP, pos);
    }
    for (let i = 0; i < 22; i++) yield frame(G.PALM, pos);
    for (let i = 0; i < 70; i++) yield frame(G.PEN_UP, [pos[0] + Math.sin(i / 10) * 3, pos[1]]);
  }
}

function startDemo() {
  if (video.srcObject) { video.srcObject.getTracks().forEach((t) => t.stop()); video.srcObject = null; }
  resizeTo(1280, 720); writer.resetAll(); writer.canvas.clear();
  const gen = demoScript(); demo = { next: () => gen.next().value };
  mode = "demo"; $("intro").classList.add("hidden");
  writer.say("Mode demo: tulisan tangan disimulasikan otomatis", now(), "ok");
}
function stopDemo() { demo = null; }

// ================================================================ tombol & keyboard
$("startBtn").onclick = startCamera;
$("demoBtn").onclick = startDemo;
$("soundBtn").onclick = () => { const on = speaker.toggle(); writer.say(on ? "Suara aktif" : "Suara dimatikan", now(), on ? "ok" : "warn"); };
$("btnLetter").onclick = () => writer.commitLetter(now());
$("btnWord").onclick = () => { if (writer.canvas.hasInk()) writer.commitLetter(now()); writer.finalizeWord(now()); };
$("btnUndo").onclick = () => writer.undo(now());
$("btnReset").onclick = () => { writer.resetAll(); $("wordFinal").textContent = ""; lastHistKey = ""; $("wordStatus").textContent = ""; $("wordTrail").textContent = ""; writer.say("Semua direset", now()); };
$("btnCsv").onclick = () => {
  if (!writer.history.length) return writer.say("Belum ada kata untuk diunduh", now(), "warn");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([writer.historyCSV()], { type: "text/csv" }));
  a.download = "riwayat_kata.csv"; a.click(); URL.revokeObjectURL(a.href);
};
document.addEventListener("keydown", (e) => {
  if (!writer || e.target.tagName === "INPUT") return;
  const k = e.key;
  if (k === " ") { e.preventDefault(); $("btnLetter").click(); }
  else if (k === "Enter") { e.preventDefault(); $("btnWord").click(); }
  else if (k === "Backspace") { e.preventDefault(); $("btnUndo").click(); }
  else if (k === "s" || k === "S") $("soundBtn").click();
  else if (k === "h" || k === "H") { showLegend = !showLegend; $("legendCard").classList.toggle("hidden", !showLegend); }
  else if (k === "0") $("btnReset").click();
});
$("demoBtn").disabled = true;
init();
