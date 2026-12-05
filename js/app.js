import { createHand3D } from "./hand3d.js";
import { WordModel, frameFeatures, motion } from "./sequence.js";
import { VerifiedCNN, makeViews } from "./cnn.js";
import { setMode, setPoseMode, loadHandLandmarker, loadPoseLandmarker, detectVideo, detectImage, handsVideo, poseVideo, handsImage, poseImage, CONNECTIONS } from "./vision.js";
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
let lang = "en"; const BN = "০১২৩৪৫৬৭৮৯", toBn = n => String(n).replace(/\d/g, d => BN[d]);
const T = { idle: ["—", "—"], verified: ["VERIFIED", "যাচাইকৃত"], uncertain: ["NOT SURE", "নিশ্চিত নই"], rejected: ["NO HAND", "হাত নেই"] };
const CK = { hand: ["Hand", "হাত"], agreement: ["Views agree", "ভিউ মিল"], confidence: ["Confident", "আত্মবিশ্বাস"], margin: ["Margin", "ব্যবধান"] };

/* ---------- language, feed ---------- */
function applyLang() { $$("[data-en]").forEach(e => e.innerHTML = e.dataset[lang] ?? e.dataset.en); $("#lang").textContent = lang === "en" ? "বাং" : "EN"; document.documentElement.lang = lang; renderSent(); renderSummary(); if (last) show(last); }
$("#lang").onclick = () => { lang = lang === "en" ? "bn" : "en"; applyLang(); };
const feed = $("#feed"), secs = $$("section"); secs.forEach(() => $("#dots").appendChild(document.createElement("i"))); let cur = 0;
function mark() { cur = Math.round(feed.scrollTop / feed.clientHeight); $$("#dots i").forEach((d, k) => d.classList.toggle("on", k === cur)); $("#prog").style.transform = `scaleX(${feed.scrollTop / Math.max(1, feed.scrollHeight - feed.clientHeight)})`; }
feed.addEventListener("scroll", mark, { passive: true }); mark();
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) e.target.classList.add("in"); else if (!["s-studio", "s-batch"].includes(e.target.id)) e.target.classList.remove("in"); }), { root: feed, threshold: .25 }); secs.forEach(s => io.observe(s));
const goTo = i => secs[Math.max(0, Math.min(secs.length - 1, i))].scrollIntoView({ behavior: "smooth" });
$("#next").onclick = () => goTo(cur >= secs.length - 1 ? 0 : cur + 1); $("#go-studio").onclick = () => goTo(1);
addEventListener("keydown", e => { if (e.key === "ArrowDown") { e.preventDefault(); goTo(cur + 1); } if (e.key === "ArrowUp") { e.preventDefault(); goTo(cur - 1); } });

/* ---------- model loading ---------- */
const view = $("#view"), ov = $("#ov"), octx = ov.getContext("2d"), msg = $("#msg"), say = t => msg.textContent = t;
let outLang = localStorage.getItem("sa-out") || "bn", mode = "letters", words = null, wordsTried = false; const mirror = createHand3D($("#mirror"), { scale: .3 });
let cnn = null, last = null, stream = null, live = false, timer = 0, stable = { k: null, n: 0 };
const pill = (t, c) => { $("#modelState").textContent = t; $("#modelState").className = "pill " + (c || ""); };
// The CNN and MediaPipe are independent. A slow/blocked hand-model download must not
// leave the upload control looking dead; the specific failed step is shown to the user.
VerifiedCNN.load().then(m => { cnn = m; pill("CNN ready" + (m.rel.calibrated ? " · calibrated" : ""), "ok"); initReport(); initAbc(); initEda(); say("Ready. Nothing is uploaded; all runs on your device."); })
  .catch(e => { pill("CNN error", "err"); say("CNN load error: " + e.message); });
loadHandLandmarker().catch(e => { pill("hand model error", "err"); say("Hand model could not load: " + e.message + ". Check HTTPS/internet, then reload."); });
const need = () => { if (!cnn) { say("Model is still loading…"); return false; } return true; };

/* ---------- drawing & result UI ---------- */
function fit(w, h) { view.style.setProperty("--ar", `${w}/${h}`); view.style.setProperty("--arn", w / h); ov.width = w; ov.height = h; }
function draw(L) { octx.clearRect(0, 0, ov.width, ov.height); if (!L) return; const w = ov.width, h = ov.height, css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  octx.lineWidth = Math.max(2, w / 300); octx.strokeStyle = css("--a"); octx.shadowColor = css("--a"); octx.shadowBlur = 10;
  CONNECTIONS.forEach(([a, b]) => { octx.beginPath(); octx.moveTo(L[a].x * w, L[a].y * h); octx.lineTo(L[b].x * w, L[b].y * h); octx.stroke(); });
  octx.fillStyle = css("--c"); L.forEach(p => { octx.beginPath(); octx.arc(p.x * w, p.y * h, Math.max(3, w / 190), 0, 7); octx.fill(); }); octx.shadowBlur = 0; }
function clearMedia() { clearTimeout(timer); live = false; stable = { k: null, n: 0 }; if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  $$("#view video,#view img").forEach(e => e.remove()); octx.clearRect(0, 0, ov.width, ov.height); view.classList.remove("live", "mirror"); $("#ph").style.display = ""; view.style.removeProperty("--ar"); view.style.removeProperty("--arn"); }
const pick = d => outLang === "bn" ? d.bn : d.en, other = d => outLang === "bn" ? d.en : d.bn;
function show(d, note) {
  last = d; const v = $("#verdict"); v.dataset.v = d ? d.verdict : "idle"; $("#badge").textContent = T[d ? d.verdict : "idle"][lang === "bn" ? 1 : 0];
  $$("#outLang button").forEach(b => b.classList.toggle("on", b.dataset.l === outLang));
  if (!d) { $("#code").textContent = "—"; $("#cf").style.width = 0; $("#top3").innerHTML = ""; $("#checks").innerHTML = ""; $("#vmeta").textContent = ""; return; }
  const ok = d.verdict === "verified";
  $("#code").textContent = ok ? pick(d) : "?";
  $("#status").textContent = ok ? `${pick(d)} · ${other(d)}` + (d.classNo ? ` · ${lang === "bn" ? "ক্লাস " + toBn(d.classNo) : "class " + d.classNo}` : "") : d.verdict === "rejected" ? (lang === "bn" ? "কোনো হাত পাওয়া যায়নি, উত্তর আটকে রাখা হয়েছে" : "No hand found, answer withheld") : (lang === "bn" ? "নিশ্চিত নই, উত্তর আটকে রাখা হয়েছে" : "Not sure, answer withheld");
  $("#cf").style.width = (d.confidence * 100).toFixed(0) + "%"; $("#vmeta").textContent = `${(d.confidence * 100).toFixed(1)}%` + (d.threshold ? ` · need ≥ ${(d.threshold * 100).toFixed(0)}%` : "") + (d.views ? ` · ${d.agree}/${d.views} views` : "") + (note ? " · " + note : "");
  $("#top3").innerHTML = (d.top3 || []).map(t => `<span>${pick(t)} ${(t.p * 100).toFixed(0)}% <i style="width:${Math.max(3, t.p * 60)}px"></i></span>`).join("");
  $("#checks").innerHTML = Object.entries(d.checks || {}).map(([k, y]) => `<span class="${y ? "y" : "n"}">${y ? "✓" : "✗"} ${(CK[k] || [k, k])[lang === "bn" ? 1 : 0]}</span>`).join("");
}
$$("#outLang button").forEach(b => b.onclick = () => { outLang = b.dataset.l; localStorage.setItem("sa-out", outLang); show(last); renderSent(); initReport(); initAbc(); });
$$("#mode button").forEach(b => b.onclick = () => { mode = b.dataset.m; $$("#mode button").forEach(x => x.classList.toggle("on", x === b)); clearMedia(); show(null); say(mode === "words" ? "Words mode: sign a word with both hands in view, shoulders visible." : "Letters mode: one clear static sign."); if (mode === "words") ensureWords(); });
async function ensureWords() { if (words || wordsTried || !cnn) return words; wordsTried = true; try { words = await WordModel.load("models/", cnn.man.sequence); } catch (e) { say("Word model error: " + e.message); } if (!words) say("No trained word model yet. Run training/train_sequence_bigru.py and copy its output into models/ (see README). Landmarks still work."); return words; }

/* ---------- analysis ---------- */
async function analyse(cv, L) { return cnn.decide(makeViews(cv, L), !!L); }
const toCanvas = (src, w, h, max = 1024) => { const k = Math.min(1, max / Math.max(w, h)), c = document.createElement("canvas"); c.width = Math.round(w * k); c.height = Math.round(h * k); c.getContext("2d").drawImage(src, 0, 0, c.width, c.height); return c; };

/* live camera. letters: CNN + 4 checks + 4-frame stability. words: 2 hands + pose -> 32-frame window -> temporal CNN */
$("#cam").onclick = async () => { if (!need()) return; clearMedia();
  try { if (!navigator.mediaDevices?.getUserMedia) throw new Error("camera needs HTTPS or localhost");
    const lm = await setMode("VIDEO"), pm = mode === "words" ? await setPoseMode("VIDEO") : null; if (mode === "words") await ensureWords();
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 } }, audio: false });
    const v = document.createElement("video"); v.srcObject = stream; v.muted = true; v.playsInline = true; await v.play(); fit(v.videoWidth || 640, v.videoHeight || 480);
    view.prepend(v); view.classList.add("live", "mirror"); $("#ph").style.display = "none"; live = true; say(mode === "words" ? "Live words: sign the word, then rest for a second." : "Live. Hold the sign steady for about a second.");
    const off = document.createElement("canvas"); off.width = v.videoWidth; off.height = v.videoHeight; const buf = []; let lastEval = 0, prevWord = null;
    const tick = async () => { if (!live) return; try { const now = performance.now();
        if (mode === "words") { const hs = handsVideo(lm, v, now), pf = poseVideo(pm, v, now), r = frameFeatures(hs, pf); draw(hs[0] || null); if (hs[0]) mirror.feed(hs[0]); buf.push(r.f); if (buf.length > 60) buf.shift();
          const okFrac = buf.filter(f => f.some(x => x !== 0)).length / Math.max(1, buf.length);
          if (words && now - lastEval > 700 && buf.length >= 40 && okFrac > .6 && motion(buf.slice(-40)) > .004) { lastEval = now; const d = await words.predict(buf.slice(-40)); if (d.verdict === "verified") { const same = prevWord === d.index; d.checks.stable = same; if (!same) d.verdict = "uncertain"; } prevWord = d.index; show(d, "needs 2 matching reads"); }
          else if (!words && now - lastEval > 2500) { lastEval = now; $("#status").textContent = lang === "bn" ? "শব্দ-মডেল এখনো ট্রেইন হয়নি" : "Word model not trained yet"; } }
        else { const L = detectVideo(lm, v, now); draw(L); mirror.feed(L); off.getContext("2d").drawImage(v, 0, 0);
          const d = await analyse(off, L), k = d.verdict === "verified" ? d.classNo : null; stable = k && k === stable.k ? { k, n: stable.n + 1 } : { k, n: k ? 1 : 0 };
          if (d.verdict === "verified" && stable.n < 4) { d.verdict = "uncertain"; d.checks.agreement = false; show(d, `stabilising ${stable.n}/4`); } else show(d); } } catch (e) { say(e.message); }
      timer = setTimeout(tick, mode === "words" ? 66 : 120); }; tick();
  } catch (e) { clearMedia(); say("Camera error: " + e.message); } };
$("#stop").onclick = () => { clearMedia(); show(null); say("Stopped."); };

/* photos (many, drag & drop) */
const gal = []; const GAL = $("#gal");
const isImageFile = f => f && (f.type?.startsWith("image/") || /\.(avif|bmp|gif|jpe?g|png|webp)$/i.test(f.name || ""));
async function fileToCanvas(f) {
  if (globalThis.createImageBitmap) {
    try {
      const bmp = await createImageBitmap(f, { imageOrientation: "from-image" });
      const cv = toCanvas(bmp, bmp.width, bmp.height); bmp.close?.(); return cv;
    } catch {}
  }
  const img = new Image(); img.src = URL.createObjectURL(f); await img.decode();
  const cv = toCanvas(img, img.naturalWidth, img.naturalHeight); URL.revokeObjectURL(img.src); return cv;
}
let photoBusy = false;
async function runPhotos(files) {
  if (photoBusy || !need()) return;
  const list = [...files].filter(isImageFile);
  if (!list.length) return say("No supported image found. Choose JPG, PNG, WEBP, GIF, BMP or AVIF.");
  photoBusy = true; clearMedia(); if (mode !== "letters") $$("#mode button")[0].click(); let lm;
  try { lm = await setMode("IMAGE"); } catch (e) { photoBusy = false; return say("Hand model error: " + e.message + ". Reload the HTTPS page and try again."); }
  let i = 0;
  for (const f of list) { say(`Checking ${++i}/${list.length}: ${f.name}`);
    try { const cv = await fileToCanvas(f), L = detectImage(lm, cv), d = await analyse(cv, L);
      const th = toCanvas(cv, cv.width, cv.height, 220).toDataURL("image/jpeg", .8), m = /^(\d{1,2})[_\-\s.]/.exec(f.name), exp = m ? m[1] : null;
      gal.unshift({ name: f.name, th, d, exp, ok: exp == null ? null : (d.verdict === "verified" ? d.classNo === exp : false), correctGuess: exp != null && d.classNo === exp });
      fit(cv.width, cv.height); $$("#view img").forEach(e => e.remove()); const im = new Image(); im.src = th; im.className = "shot"; view.prepend(im); $("#ph").style.display = "none"; draw(L); mirror.feed(L); show(d);
    } catch (e) { gal.unshift({ name: f.name, th: "", d: { verdict: "rejected", bn: "?", en: "unreadable", classNo: "-", confidence: 0, checks: {} }, exp: null }); say(`${f.name}: ${e.message || "could not be read"}`); }
    renderGal(); }
  photoBusy = false; say(`Done: ${list.length} photo(s) checked locally.`); }
$("#pick").onclick = () => $("#img").click();
$("#img").onchange = e => { const files = [...(e.target.files || [])]; e.target.value = ""; runPhotos(files); };
["dragover", "dragenter"].forEach(ev => view.addEventListener(ev, e => { e.preventDefault(); view.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => view.addEventListener(ev, e => { e.preventDefault(); view.classList.remove("over"); }));
view.addEventListener("drop", e => runPhotos(e.dataTransfer.files));
function renderGal() { GAL.innerHTML = gal.slice(0, 60).map(g => `<div class="card ${g.d.verdict}"><i>${g.d.verdict === "verified" ? "✓" : g.d.verdict === "uncertain" ? "?" : "✗"}</i>${g.ok === true ? '<span class="ok">✅</span>' : g.ok === false ? '<span class="bad">❌</span>' : ""}<img src="${g.th}" alt=""><b>${g.d.verdict === "verified" ? g.d.bn : g.d.verdict === "uncertain" ? "?" : "—"}</b><small>${g.d.en} · ${(g.d.confidence * 100).toFixed(0)}%</small></div>`).join(""); renderSummary(); }
function renderSummary() { const n = gal.length; if (!n) return $("#sum").textContent = lang === "bn" ? "এখনো কোনো ছবি যাচাই হয়নি।" : "No photos checked yet.";
  const v = gal.filter(g => g.d.verdict === "verified").length, lbl = gal.filter(g => g.exp != null), ver = lbl.filter(g => g.d.verdict === "verified"), right = ver.filter(g => g.ok).length;
  $("#sum").innerHTML = `<b>${n}</b> photos · <b>${v}</b> verified · <b>${n - v}</b> withheld` + (lbl.length ? `<br>On labelled files: verified answers correct <b>${right}/${ver.length}</b>${ver.length ? " (" + (right / ver.length * 100).toFixed(1) + "%)" : ""}; coverage ${(ver.length / lbl.length * 100).toFixed(0)}%` : ""); }
$("#csv").onclick = () => { const rows = ["file,verdict,class_no,bangla,english,confidence,expected"].concat(gal.map(g => [g.name, g.d.verdict, g.d.classNo, g.d.bn, g.d.en, g.d.confidence.toFixed(4), g.exp ?? ""].map(x => `"${String(x).replace(/"/g, '""')}"`).join(","))); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(["\ufeff" + rows.join("\n")], { type: "text/csv" })); a.download = "signaura-results.csv"; a.click(); };

/* video file: vote over 12 frames, strict agreement */
$("#vid").onchange = async e => { const f = e.target.files[0]; e.target.value = ""; if (!f || !need()) return; if (mode === "words") return wordsVideo(f); clearMedia(); const v = document.createElement("video"); v.src = URL.createObjectURL(f); v.muted = true; v.playsInline = true; v.controls = true;
  await new Promise(r => v.addEventListener("loadedmetadata", r, { once: true })); fit(v.videoWidth, v.videoHeight); view.prepend(v); $("#ph").style.display = "none";
  try { const lm = await setMode("IMAGE"), N = 12, votes = {}; let hands = 0, verified = 0, best = null;
    for (let i = 0; i < N; i++) { v.currentTime = Math.min(v.duration - .05, (i + .5) / N * v.duration); await new Promise(r => v.addEventListener("seeked", r, { once: true }));
      const cv = toCanvas(v, v.videoWidth, v.videoHeight, 800), L = detectImage(lm, cv); draw(L); say(`Frame ${i + 1}/${N}`); if (!L) continue; hands++; const d = await analyse(cv, L);
      if (d.verdict === "verified") { verified++; votes[d.classNo] = (votes[d.classNo] || 0) + 1; if (!best || d.confidence > best.confidence) best = d; } }
    const top = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
    if (best && top[1] >= 4 && top[1] / verified >= .7 && top[0] === best.classNo) { show(best, `${top[1]}/${hands} frames agree`); say("Video verified."); }
    else { const d = best || { verdict: hands ? "uncertain" : "rejected", classNo: "-", bn: "?", en: "-", confidence: 0, threshold: 0, agree: 0, views: 0, checks: {}, top3: [] }; d.verdict = hands ? "uncertain" : "rejected"; show(d, `${verified}/${hands} frames verified`); say("Video not consistent enough, so no answer is given."); }
  } catch (er) { say("Video error: " + er.message); } };


async function wordsVideo(f) { clearMedia(); const v = document.createElement("video"); v.src = URL.createObjectURL(f); v.muted = true; v.playsInline = true; v.controls = true;
  await new Promise(r => v.addEventListener("loadedmetadata", r, { once: true })); fit(v.videoWidth, v.videoHeight); view.prepend(v); $("#ph").style.display = "none";
  try { const lm = await setMode("IMAGE"), pm = await setPoseMode("IMAGE"); await ensureWords(); const N = 32, frames = []; let good = 0;
    for (let i = 0; i < N; i++) { v.currentTime = Math.min(v.duration - .03, (i + .5) / N * v.duration); await new Promise(r => v.addEventListener("seeked", r, { once: true }));
      const cv = toCanvas(v, v.videoWidth, v.videoHeight, 640), hs = handsImage(lm, cv), r = frameFeatures(hs, poseImage(pm, cv)); draw(hs[0] || null); if (hs[0]) mirror.feed(hs[0]); frames.push(r.f); if (r.ok && hs.length) good++; say(`Frame ${i + 1}/${N}`); }
    if (good < 20) { show({ verdict: "rejected", bn: "?", en: "?", confidence: 0, checks: { hand: false } }, `hands+shoulders in ${good}/${N} frames`); return say("Not enough hand/pose frames, so no answer is given."); }
    if (!words) return say("Landmarks extracted, but no word model is trained yet (see README).");
    const d = await words.predict(frames); show(d, `${good}/${N} frames usable`); say(d.verdict === "verified" ? "Video verified." : "Not sure, so no answer is given.");
  } catch (er) { say("Video error: " + er.message); } }

/* ---------- sentence, speak, copy, history ---------- */
let sent = [], hist = []; try { hist = JSON.parse(localStorage.getItem("sa-hist") || "[]"); } catch {}
const ok = () => last && last.verdict === "verified";
function renderSent() { $("#sent").innerHTML = sent.map(s => `<span>${pick(s)}</span>`).join(""); $("#sent").dataset.ph = lang === "bn" ? "যাচাইকৃত অক্ষর এখানে যোগ হবে…" : "Verified letters appear here…"; }
$("#add").onclick = () => { if (!ok()) return say("Only VERIFIED answers can be added."); sent.push({ bn: last.bn, en: last.en }); renderSent(); };
$("#sav").onclick = () => { if (!ok()) return say("Only VERIFIED answers can be saved."); hist.unshift({ bn: last.bn, c: last.confidence, t: Date.now() }); try { localStorage.setItem("sa-hist", JSON.stringify(hist.slice(0, 50))); } catch {} say("Saved on this device."); };
const text = () => sent.length ? sent.map(s => pick(s)).join(outLang === "bn" ? "" : " ") : ok() ? pick(last) : "";
$("#spk").onclick = () => { const t = text(); if (!t || !window.speechSynthesis) return say("Nothing verified to speak."); const u = new SpeechSynthesisUtterance(t); u.lang = outLang === "bn" ? "bn-BD" : "en-US"; speechSynthesis.cancel(); speechSynthesis.speak(u); };
$("#cpy").onclick = async () => { const t = text(); if (!t) return say("Nothing verified to copy."); try { await navigator.clipboard.writeText(t); say("Copied."); } catch { say("Copy blocked by the browser."); } };

/* ---------- report & alphabet ---------- */
function initReport() { const r = cnn.report, rel = cnn.rel;
  $("#relnote").textContent = rel.calibrated ? `Thresholds calibrated on out-of-fold predictions: confidence ≥ ${(rel.conf_threshold * 100).toFixed(0)}%, margin ≥ ${(rel.margin_threshold * 100).toFixed(0)}%, temperature ${rel.temperature}.` : "Using conservative default thresholds (not yet calibrated). Run training/cnn_cv_pipeline.py and copy reliability.json + cv-report.json into models/ to calibrate them on your own data.";
  if (!r) { $("#bars").innerHTML = `<div class="note">No per-class report yet. The published 96% figures come from the dataset authors' split. Run <code>training/cnn_cv_pipeline.py</code> for grouped cross-validation and class-wise accuracy, then place <code>cv-report.json</code> in <code>models/</code>.</div>`; $("#repnote").textContent = ""; return; }
  $("#cvstat b").textContent = `${(r.cv.mean_accuracy * 100).toFixed(1)}% ± ${(r.cv.std_accuracy * 100).toFixed(1)}`;
  $("#bars").innerHTML = [...r.per_class].sort((a, b) => a.accuracy - b.accuracy).map(c => `<div class="brow ${c.accuracy < .9 ? "weak" : ""}"><b>${pick(c)}</b><div class="t"><i style="width:${c.accuracy * 100}%"></i></div><em>${(c.accuracy * 100).toFixed(0)}% · n=${c.support}</em></div>`).join("");
  $("#repnote").textContent = `Test accuracy (held-out, grouped): ${(r.test.accuracy * 100).toFixed(2)}% · macro-F1 ${(r.test.macro_f1 * 100).toFixed(1)}% · weakest classes shown first.`; }
function initAbc() { $("#abc").innerHTML = cnn.bn.map((b, i) => `<div><b>${outLang === "bn" ? b : cnn.en[i]}</b><small>${outLang === "bn" ? cnn.en[i] : b}</small></div>`).join(""); $$("#abc div").forEach((d, i) => d.onclick = () => { $$("#abc div").forEach(x => x.classList.remove("on")); d.classList.add("on"); say(`${cnn.bn[i]} = ${cnn.en[i]} (class ${cnn.classNo[i]})`); }); }

/* ---------- EDA ---------- */
async function initEda() { let r = null; try { const x = await fetch("models/eda-report.json"); if (x.ok) r = await x.json(); } catch {}
  const st = (k, v) => `<div class="glass stat"><span>${k}</span><b>${v}</b></div>`;
  if (!r) { $("#edastats").innerHTML = st("IMAGES", "10,874") + st("CLASSES", "38") + st("SIGNERS", "36"); $("#edatabs").innerHTML = ""; $("#edabars").innerHTML = "";
    $("#edanote").innerHTML = "Published facts for RSBdSL38: 10,874 still images, 38 classes, 36 signers, official split 8,685 / 1,086 / 1,103. Your own EDA (class balance, image size, brightness, blur, duplicates, hand-detection rate) appears here after you run <code>training/eda.py</code> and copy <code>eda-report.json</code> into <code>models/</code>."; return; }
  $("#edastats").innerHTML = st("IMAGES", r.images.toLocaleString()) + st("CLASSES", r.classes) + st("IMBALANCE", r.imbalance_ratio.toFixed(2) + "×") + st("DUPLICATE GROUPS", r.leakage?.images_in_multi_image_groups ?? "—") + st("HAND FOUND", r.hand_detect_rate == null ? "—" : (r.hand_detect_rate * 100).toFixed(1) + "%") + st("MEDIAN SIZE", r.size.median_w + "×" + r.size.median_h);
  const tabs = { counts: "Class balance", brightness: "Brightness", blur: "Sharpness", aspect: "Aspect ratio" }; let cur = "counts";
  const draw = () => { $("#edatabs").innerHTML = Object.entries(tabs).map(([k, v]) => `<button data-k="${k}" class="${k === cur ? "on" : ""}">${v}</button>`).join(""); $$("#edatabs button").forEach(b => b.onclick = () => { cur = b.dataset.k; draw(); });
    if (cur === "counts") { const mx = Math.max(...r.per_class.map(c => c.count)); $("#edabars").innerHTML = [...r.per_class].sort((a, b) => a.count - b.count).map(c => `<div class="brow ${c.count < r.median_class_count * .6 ? "weak" : ""}"><b>${c.name}</b><div class="t"><i style="width:${c.count / mx * 100}%"></i></div><em>${c.count}</em></div>`).join(""); $("#edanote").textContent = `Red bars have fewer than 60% of the median class count (${r.median_class_count}); training uses balanced sampling so rare classes are not drowned out.`; }
    else { const h = r.hist[cur]; const mx = Math.max(...h.counts); $("#edabars").innerHTML = `<div class="hist">${h.counts.map(c => `<i style="height:${c / mx * 100}%" title="${c}"></i>`).join("")}</div><div class="hnote"><span>${h.edges[0].toFixed(1)}</span><span>${tabs[cur]}</span><span>${h.edges[h.edges.length - 1].toFixed(1)}</span></div>`; $("#edanote").textContent = r.notes?.[cur] || ""; } };
  draw(); }
applyLang();
