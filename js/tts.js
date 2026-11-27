// tts.js — Membacakan kata baku memakai suara bawaan browser (Web Speech API).
// Tidak butuh server maupun internet tambahan; suara bahasa Indonesia dipilih otomatis
// bila tersedia (mis. "Google Bahasa Indonesia" di Chrome, "Damayanti" di Safari/macOS,
// "Microsoft Andika/Gadis" di Edge/Windows).

import { C } from "./config.js";

export class Speaker {
  constructor() {
    this.synth = typeof window !== "undefined" ? window.speechSynthesis : null;
    this.enabled = C.TTS_ENABLED;
    this.speaking = false; this.lastText = ""; this.voice = null;
    this.available = !!this.synth;
    if (this.synth) {
      const pick = () => {
        const vs = this.synth.getVoices();
        this.voice = vs.find((v) => /^id(-|_|$)/i.test(v.lang)) || vs.find((v) => /indones/i.test(v.name)) || null;
      };
      pick();
      this.synth.addEventListener?.("voiceschanged", pick);
    }
  }

  get voiceName() { return this.voice ? this.voice.name : "suara bawaan (bukan bahasa Indonesia)"; }
  toggle() { this.enabled = !this.enabled; if (!this.enabled) this.synth?.cancel(); return this.enabled; }

  speak(text) {
    text = (text || "").trim().toLowerCase();       // huruf kecil: hindari dieja per huruf
    if (!this.enabled || !this.available || !text) return false;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = C.TTS_LANG; u.rate = C.TTS_RATE;
    if (this.voice) u.voice = this.voice;
    u.onstart = () => { this.speaking = true; this.lastText = text; };
    u.onend = u.onerror = () => { this.speaking = false; };
    this.synth.cancel();
    this.synth.speak(u);
    this.lastText = text;
    return true;
  }
}
