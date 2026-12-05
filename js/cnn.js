// RSBdSL38-style static-image CNN ensemble + "never answer wrong" decision layer.
// tf and tflite are UMD globals loaded in index.html.
const SIZE = 224;
export class VerifiedCNN {
  static async load(base = "models/") {
    const J = async u => { const r = await fetch(base + u); if (!r.ok) throw new Error(u + " HTTP " + r.status); return r.json(); };
    const man = await J("manifest.json"), labels = await J(man.labels);
    const rel = await J(man.reliability).catch(() => ({ calibrated: false, temperature: 1, conf_threshold: .8, margin_threshold: .25, per_class_threshold: {} }));
    const report = await J(man.report).catch(() => null);
    tflite.setWasmPath("tflite/"); await tf.ready();
    const models = await Promise.all(man.models.map(m => tflite.loadTFLiteModel(base + m.file)));
    models.forEach(m => { if (m.inputs[0].shape.join() !== `1,${SIZE},${SIZE},3`) throw new Error("unexpected model input " + m.inputs[0].shape); });
    return new VerifiedCNN(man, models, labels, rel, report);
  }
  constructor(man, models, labels, rel, report) {
    this.man = man; this.models = models; this.rel = rel; this.report = report;
    this.classNo = labels.class_order.map(String); this.bn = labels.labels_bn; this.en = labels.labels_en; this.n = this.bn.length;
  }
  // probabilities of one view, averaged over all ensemble members
  async viewProbs(src) {
    const acc = new Float32Array(this.n);
    for (const m of this.models) {
      const out = tf.tidy(() => m.predict(tf.image.resizeBilinear(tf.browser.fromPixels(src).toFloat(), [SIZE, SIZE]).div(255).expandDims(0)));
      const p = await out.data(); out.dispose(); for (let i = 0; i < this.n; i++) acc[i] += p[i] / this.models.length;
    }
    return acc;
  }
  temper(p) { const T = this.rel.temperature || 1; if (T === 1) return p; const q = p.map(v => Math.pow(Math.max(v, 1e-9), 1 / T)); const s = q.reduce((a, b) => a + b, 0); return q.map(v => v / s); }
  // views: [{name, canvas}] ; handFound: bool  ->  decision object
  async decide(views, handFound) {
    const vp = []; for (const v of views) vp.push(await this.viewProbs(v.canvas));
    const mean = new Float32Array(this.n); vp.forEach(p => p.forEach((x, i) => mean[i] += x / vp.length));
    const p = this.temper(mean), order = [...p.keys()].sort((a, b) => p[b] - p[a]), i1 = order[0], p1 = p[i1], p2 = p[order[1]];
    const argmax = a => a.indexOf(Math.max(...a)), agree = vp.filter(x => argmax([...x]) === i1).length;
    const thr = Math.max(this.rel.conf_threshold ?? .8, this.rel.per_class_threshold?.[this.classNo[i1]] ?? 0);
    const checks = { hand: handFound, confidence: p1 >= thr, margin: p1 - p2 >= (this.rel.margin_threshold ?? .25), agreement: agree >= Math.ceil(vp.length * 2 / 3) };
    const pass = Object.values(checks).every(Boolean);
    return { index: i1, classNo: this.classNo[i1], bn: this.bn[i1], en: this.en[i1], confidence: p1, threshold: thr, checks, agree, views: vp.length,
      verdict: !handFound ? "rejected" : pass ? "verified" : "uncertain", top3: order.slice(0, 3).map(i => ({ i, classNo: this.classNo[i], bn: this.bn[i], en: this.en[i], p: p[i] })), probabilities: p };
  }
}
// build the views fed to the CNN: whole image (matches training), tight hand crop, slight centre zoom
export function makeViews(cv, L) {
  const views = [{ name: "full", canvas: cv }];
  const sub = (x, y, w, h) => { const c = document.createElement("canvas"); c.width = Math.max(32, Math.round(w)); c.height = Math.max(32, Math.round(h)); c.getContext("2d").drawImage(cv, x, y, w, h, 0, 0, c.width, c.height); return c; };
  if (L) {
    const xs = L.map(p => p.x * cv.width), ys = L.map(p => p.y * cv.height), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const side = Math.max(x1 - x0, y1 - y0) * 1.5, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, s = Math.min(side, cv.width, cv.height);
    views.push({ name: "hand", canvas: sub(Math.min(Math.max(0, cx - s / 2), cv.width - s), Math.min(Math.max(0, cy - s / 2), cv.height - s), s, s) });
  }
  const zw = cv.width * .88, zh = cv.height * .88; views.push({ name: "zoom", canvas: sub((cv.width - zw) / 2, (cv.height - zh) / 2, zw, zh) });
  return views;
}
