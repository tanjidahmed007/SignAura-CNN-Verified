// Word-level (video) recognition: MediaPipe hands+pose -> 144 features/frame -> 32-frame window -> temporal CNN (TFLite).
// MUST match training/train_sequence_cnn.py exactly: frame_features(), resample().
export const T = 32, F = 144, POSE_IDX = [11, 12, 13, 14, 15, 16];   // shoulders, elbows, wrists
export function frameFeatures(hands, pose) {
  const f = new Float32Array(F); if (!pose) return { f, ok: false };
  const l = pose[11], r = pose[12], cx = (l.x + r.x) / 2, cy = (l.y + r.y) / 2, cz = (l.z + r.z) / 2, sc = Math.max(Math.hypot(l.x - r.x, l.y - r.y), 1e-3);
  const hs = (hands || []).slice().sort((a, b) => a[0].x - b[0].x).slice(0, 2);                           // order hands left->right in the image
  hs.forEach((h, k) => h.slice(0, 21).forEach((p, i) => { const o = k * 63 + i * 3; f[o] = (p.x - cx) / sc; f[o + 1] = (p.y - cy) / sc; f[o + 2] = (p.z - cz) / sc; }));
  POSE_IDX.forEach((pi, i) => { const p = pose[pi], o = 126 + i * 3; f[o] = (p.x - cx) / sc; f[o + 1] = (p.y - cy) / sc; f[o + 2] = (p.z - cz) / sc; });
  return { f, ok: true, handsSeen: hs.length };
}
export function resample(frames, n = T) { const m = frames.length, out = new Float32Array(n * F); for (let i = 0; i < n; i++) { const j = m === 1 ? 0 : Math.round(i * (m - 1) / (n - 1)); out.set(frames[j], i * F); } return out; }
export const motion = frames => { let s = 0; for (let i = 1; i < frames.length; i++) { let d = 0; for (let k = 0; k < F; k++) d += Math.abs(frames[i][k] - frames[i - 1][k]); s += d / F; } return s / Math.max(1, frames.length - 1); };
export class WordModel {
  static async load(base, entry) {
    if (!entry) return null; const labels = await (await fetch(base + entry.labels)).json(), rel = await (await fetch(base + entry.reliability)).json().catch(() => ({ conf_threshold: .85, margin_threshold: .3, temperature: 1 }));
    const model = await tflite.loadTFLiteModel(base + entry.file); const sh = model.inputs[0].shape.join(); if (sh !== `1,${T},${F}`) throw new Error("sequence model input must be 1x32x144, got " + sh);
    return new WordModel(model, labels, rel);
  }
  constructor(m, l, r) { this.m = m; this.bn = l.bn; this.en = l.en; this.classes = l.classes; this.rel = r; }
  async predict(frames) {
    const x = tf.tensor3d(resample(frames), [1, T, F]), o = this.m.predict(x); let p = Array.from(await o.data()); x.dispose(); o.dispose();
    const Tm = this.rel.temperature || 1; if (Tm !== 1) { p = p.map(v => Math.pow(Math.max(v, 1e-9), 1 / Tm)); const s = p.reduce((a, b) => a + b, 0); p = p.map(v => v / s); }
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]), i = order[0], thr = Math.max(this.rel.conf_threshold ?? .85, this.rel.per_class_threshold?.[String(i)] ?? 0);
    const checks = { confidence: p[i] >= thr, margin: p[i] - p[order[1]] >= (this.rel.margin_threshold ?? .3) };
    return { index: i, bn: this.bn[i], en: this.en[i], confidence: p[i], threshold: thr, checks, verdict: Object.values(checks).every(Boolean) ? "verified" : "uncertain", top3: order.slice(0, 3).map(k => ({ bn: this.bn[k], en: this.en[k], p: p[k] })) };
  }
}
