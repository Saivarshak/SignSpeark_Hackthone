/**
 * Browser SpeechSynthesis API helper with language preference (en-IN default)
 * and graceful fallback when voices or API are unsupported.
 */

export class SpeechHelper {
  constructor() {
    this.supported = typeof window !== "undefined" && "speechSynthesis" in window;
    this.voices = [];
  }

  getVoices() {
    if (!this.supported) return [];
    this.voices = window.speechSynthesis.getVoices() || [];
    return this.voices;
  }

  speak(text, { lang = "en-IN", voiceURI = "", rate = 1.0, pitch = 1.0 } = {}) {
    if (!this.supported) {
      return { ok: false, error: "SpeechSynthesis is not supported in this browser." };
    }
    const clean = String(text || "").trim();
    if (!clean) {
      return { ok: false, error: "Type or sign some text before speaking." };
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(clean);
      utter.lang = lang || "en-IN";
      utter.rate = Math.max(0.5, Math.min(2.0, Number(rate) || 1.0));
      utter.pitch = Math.max(0.5, Math.min(2.0, Number(pitch) || 1.0));
      const voices = this.getVoices();
      const chosen = voiceURI
        ? voices.find((v) => v.voiceURI === voiceURI)
        : voices.find((v) => v.lang && v.lang.toLowerCase().startsWith((lang || "en").toLowerCase()));
      if (chosen) utter.voice = chosen;
      window.speechSynthesis.speak(utter);
      return { ok: true, voiceName: chosen ? chosen.name : "browser default" };
    } catch (err) {
      return { ok: false, error: `Speech failed: ${err.message || err}` };
    }
  }

  stop() {
    if (this.supported) {
      window.speechSynthesis.cancel();
    }
  }
}
