// gesture.js — MediaPipe Gesture Recognizer (web) + aturan cadangan landmark +
// debouncer (padanan gesture.py).

import { C, G } from "./config.js";

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const FINGERS = { index: [8, 6], middle: [12, 10], ring: [16, 14], pinky: [20, 18] };

export function fingerStates(lm) {
  const wrist = lm[0], st = {};
  for (const [name, [tip, pip]] of Object.entries(FINGERS)) st[name] = dist(lm[tip], wrist) > dist(lm[pip], wrist) * 1.15;
  st.thumb = dist(lm[4], lm[5]) / (dist(lm[0], lm[9]) + 1e-6) > 0.55;
  return st;
}

export function ruleBasedGesture(lm) {
  const s = fingerStates(lm), four = [s.index, s.middle, s.ring, s.pinky];
  if (s.index && !s.middle && !s.ring && !s.pinky) return G.POINT;
  if (s.index && s.middle && !s.ring && !s.pinky) return G.PEN_UP;
  if (!four.some(Boolean) && !s.thumb) return G.FIST;
  if (four.every(Boolean) && s.thumb) return G.PALM;
  return G.NONE;
}

export const emptyHand = () => ({ present: false, gesture: G.NONE, score: 0, source: "-", indexTip: null, landmarks: [] });

export class GestureDetector {
  static async create(onProgress = () => {}) {
    onProgress("Memuat pustaka MediaPipe ...");
    const { FilesetResolver, GestureRecognizer } = await import("../vendor/mediapipe/vision_bundle.mjs");
    const fileset = await FilesetResolver.forVisionTasks(C.MEDIAPIPE_WASM);
    onProgress("Memuat model gestur tangan ...");
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: C.GESTURE_MODEL, delegate },
      runningMode: "VIDEO", numHands: 1,
      minHandDetectionConfidence: C.MIN_HAND_DETECTION_CONF,
      minHandPresenceConfidence: C.MIN_HAND_PRESENCE_CONF,
      minTrackingConfidence: C.MIN_TRACKING_CONF,
    });
    let rec, delegate = "GPU";
    try { rec = await GestureRecognizer.createFromOptions(fileset, opts("GPU")); }
    catch (e) { delegate = "CPU"; rec = await GestureRecognizer.createFromOptions(fileset, opts("CPU")); }
    return new GestureDetector(rec, delegate);
  }

  constructor(rec, delegate) { this.rec = rec; this.delegate = delegate; this.lastTs = -1; }

  /** video: HTMLVideoElement; mirror: koordinat dicerminkan agar cocok dengan tampilan */
  process(video, tsMs, width, height, mirror = true) {
    if (tsMs <= this.lastTs) tsMs = this.lastTs + 1;
    this.lastTs = tsMs;
    const res = this.rec.recognizeForVideo(video, tsMs);
    const out = emptyHand();
    if (!res.landmarks || !res.landmarks.length) return out;
    out.present = true;
    out.landmarks = res.landmarks[0].map((p) => [Math.round((mirror ? 1 - p.x : p.x) * width), Math.round(p.y * height)]);
    out.indexTip = out.landmarks[8];
    if (res.gestures && res.gestures[0] && res.gestures[0][0]) {
      out.modelGesture = res.gestures[0][0].categoryName || G.NONE;
      out.score = res.gestures[0][0].score;
    }
    if (out.modelGesture && out.modelGesture !== G.NONE && out.score >= C.MIN_GESTURE_SCORE) {
      out.gesture = out.modelGesture; out.source = "model";
    } else if (C.USE_RULE_FALLBACK) {
      out.gesture = ruleBasedGesture(out.landmarks);
      out.source = out.gesture !== G.NONE ? "aturan" : "-";
    }
    return out;
  }
}

export class GestureDebouncer {
  constructor(hold = C.HOLD_FRAMES, defaultHold = 5) { this.hold = hold; this.defaultHold = defaultHold; this.stable = G.NONE; this.candidate = G.NONE; this.count = 0; }
  update(raw) {
    if (raw === this.candidate) this.count++; else { this.candidate = raw; this.count = 1; }
    const need = this.hold[raw] ?? this.defaultHold;
    if (this.candidate !== this.stable && this.count >= need) { this.stable = this.candidate; return [this.stable, true]; }
    return [this.stable, false];
  }
  progress() {
    if (this.candidate === this.stable) return 0;
    return Math.min(1, this.count / Math.max(1, this.hold[this.candidate] ?? this.defaultHold));
  }
}
