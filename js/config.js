// config.js — Pengaturan versi web (padanan config.py versi Python).

export const G = {
  NONE: "None",
  POINT: "Pointing_Up",   // telunjuk      -> menulis
  PEN_UP: "Victory",      // dua jari (V)  -> pena diangkat
  FIST: "Closed_Fist",    // mengepal      -> huruf selesai
  PALM: "Open_Palm",      // telapak       -> kata selesai
  UNDO: "Thumb_Down",     // jempol bawah  -> hapus (undo)
  CLEAR: "Thumb_Up",      // jempol atas   -> kosongkan kanvas
};

export const C = {
  // file (relatif terhadap index.html)
  GESTURE_MODEL: "model/gesture_recognizer.task",
  LETTER_MODEL: "model/letter_cnn.json",
  MEDIAPIPE_WASM: "vendor/mediapipe/wasm",
  KAMUS: "data/kamus.tsv",
  TIDAK_BAKU: "data/kata_tidak_baku.csv",
  KATA_TAMBAHAN: "data/kata_tambahan.txt",

  // kamera & gestur
  CAMERA_WIDTH: 1280,
  CAMERA_HEIGHT: 720,
  MIN_HAND_DETECTION_CONF: 0.6,
  MIN_HAND_PRESENCE_CONF: 0.6,
  MIN_TRACKING_CONF: 0.5,
  MIN_GESTURE_SCORE: 0.55,
  USE_RULE_FALLBACK: true,
  HOLD_FRAMES: {
    [G.NONE]: 3, [G.POINT]: 3, [G.PEN_UP]: 3,
    [G.FIST]: 8, [G.PALM]: 10, [G.UNDO]: 10, [G.CLEAR]: 10, ILoveYou: 99,
  },

  // coretan & preprocessing (sama dengan versi Python)
  INK_THICKNESS: 10,
  MIN_POINT_DISTANCE: 3,
  ONE_EURO_MIN_CUTOFF: 1.2,
  ONE_EURO_BETA: 0.02,
  TRIM_TAIL_POINTS: 4,
  MIN_INK_POINTS: 8,
  LETTER_IMG_SIZE: 28,
  LETTER_RENDER_SIZE: 128,
  LETTER_STROKE_RATIO: 0.09,
  LOW_CONFIDENCE: 0.5,

  // NLP (sama dengan versi Python)
  NLP_PRIOR_WEIGHT: 0.5,
  NLP_PRIOR_ALPHA: 1.0,
  NLP_CHANNEL_SMOOTHING: 0.02,
  NLP_EDIT_PROB: 0.01,
  NLP_KEEP_MARGIN: 3.0,
  NLP_MAX_CORRECTION_COST: 9.0,
  NLP_USER_WORD_FREQ: 500,
  NLP_TOPK: 5,
  NLP_TOPK_INTERNAL: 50,

  // suara & tampilan
  TTS_ENABLED: true,
  TTS_LANG: "id-ID",
  TTS_RATE: 0.95,
  TTS_SPEAK_STATUS: new Set(["BAKU", "DIBAKUKAN"]),
  WORD_DISPLAY_SECONDS: 6,
};
