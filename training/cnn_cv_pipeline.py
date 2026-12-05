"""
SignAura CNN pipeline: leakage audit -> grouped, class-stratified cross-validation -> class balancing
-> backbone comparison + ensemble -> class-wise accuracy -> calibration/abstain thresholds -> final held-out test -> TFLite export.

Usage (Kaggle/Colab GPU):   pip install tensorflow scikit-learn pandas pillow
    python cnn_cv_pipeline.py --data /path/to/RSBdSL38 --out out [--meta meta.csv] [--backbones mobilenetv2 efficientnetb0]
    python cnn_cv_pipeline.py --selftest          # checks the non-TensorFlow logic on synthetic data (no dataset needed)
DATA: one sub-folder per class (folder names 0..37), images inside. If you have signer ids put them in --meta (csv: path,signer;
path relative to --data); then no signer ever appears in two folds. Without signer ids, near-duplicate clustering is used.
Nothing here can promise a number: the final TEST accuracy printed at the end is the only honest result.
"""
import os, sys, json, glob, hashlib, argparse
import numpy as np

SIZE, SEED = 224, 42

# ------------------------------------------------------------------ 1. index + leakage audit
def index_images(root):
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])   # string sort == Keras order
    paths, y = [], []
    for ci, c in enumerate(classes):
        for p in sorted(glob.glob(os.path.join(root, c, "*"))):
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")): paths.append(p); y.append(ci)
    return classes, np.array(paths), np.array(y)

def dhash(path, n=8):
    from PIL import Image
    im = Image.open(path).convert("L").resize((n + 1, n)); a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten(); return int("".join("1" if b else "0" for b in bits), 2)

def sha1(path):
    h = hashlib.sha1(); h.update(open(path, "rb").read()); return h.hexdigest()

def popcount64(x):
    x = x.astype(np.uint64); c = np.zeros(x.shape, np.uint8)
    for s in range(0, 64, 8): c += POP8[((x >> np.uint64(s)) & np.uint64(255)).astype(np.uint8)]
    return c
POP8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)

class DSU:
    def __init__(s, n): s.p = list(range(n))
    def f(s, a):
        while s.p[a] != a: s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def u(s, a, b): s.p[s.f(a)] = s.f(b)

def build_groups(paths, y, signer=None, max_ham=4):
    """Union exact duplicates, near-duplicates (dHash Hamming <= max_ham) and (optionally) all images of a signer.
    Returns group ids + a leakage report. Conflicting-label duplicates are flagged for removal."""
    n = len(paths); d = DSU(n); hs = np.array([dhash(p) for p in paths], dtype=np.uint64); shas = [sha1(p) for p in paths]
    seen = {}; [d.u(seen.setdefault(s, i), i) for i, s in enumerate(shas)]
    for i in range(n):                                              # chunked O(n^2) popcount, fine for ~11k images
        ham = popcount64(hs[i + 1:] ^ hs[i]); [d.u(i, i + 1 + j) for j in np.where(ham <= max_ham)[0]]
    if signer is not None:
        first = {}; [d.u(first.setdefault(s, i), i) for i, s in enumerate(signer)]
    g = np.array([d.f(i) for i in range(n)]); _, g = np.unique(g, return_inverse=True)
    conflict = np.zeros(n, bool)
    for gid in np.unique(g):
        idx = np.where(g == gid)[0]
        if len(set(y[idx])) > 1 and signer is None: conflict[idx] = True       # same picture, different label => label noise
    rep = {"images": int(n), "groups": int(g.max() + 1), "images_in_multi_image_groups": int(sum((g == k).sum() for k in np.unique(g) if (g == k).sum() > 1)),
           "label_conflict_images_removed": int(conflict.sum()), "grouping": "signer+duplicates" if signer is not None else "near-duplicates only"}
    return g, conflict, rep

# ------------------------------------------------------------------ 2. splits
def grouped_splits(y, g, n_splits=5, seed=SEED):
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed); return list(sgkf.split(np.zeros(len(y)), y, g))

def holdout_and_cv(y, g, n_cv=5, seed=SEED):
    """20% grouped, class-stratified TEST set (touched once at the very end); the other 80% feeds n_cv-fold grouped CV."""
    rest, test = grouped_splits(y, g, 5, seed)[0]
    folds = [(rest[a], rest[b]) for a, b in grouped_splits(y[rest], g[rest], n_cv, seed)]; return rest, test, folds

# ------------------------------------------------------------------ 3. metrics, calibration, abstention
def per_class(y, pred, k):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    return [{"class": i, "accuracy": float(r[i]), "precision": float(p[i]), "f1": float(f[i]), "support": int(s[i])} for i in range(k)]  # class accuracy == recall

def fit_temperature(P, y):
    L = np.log(np.clip(P, 1e-9, 1)); best = (1e9, 1.0)
    for T in np.arange(.5, 3.01, .05):
        q = np.exp(L / T); q /= q.sum(1, keepdims=True); nll = -np.log(q[np.arange(len(y)), y] + 1e-9).mean(); best = min(best, (nll, float(T)))
    return round(best[1], 2)

def apply_T(P, T):
    q = np.power(np.clip(P, 1e-9, 1), 1 / T); return q / q.sum(1, keepdims=True)

def choose_thresholds(P, y, target_precision=.98, k=None):
    """Smallest global confidence/margin such that ACCEPTED OOF answers reach target precision; stricter per-class thresholds for weak classes."""
    k = k or P.shape[1]; srt = np.sort(P, 1); conf, margin, pred = srt[:, -1], srt[:, -1] - srt[:, -2], P.argmax(1); best = None
    for m in (.0, .1, .2, .3):
        for c in np.arange(.5, .995, .01):
            acc = (conf >= c) & (margin >= m)
            if acc.sum() < .5 * len(y): continue
            prec = (pred[acc] == y[acc]).mean()
            if prec >= target_precision: best = (round(float(c), 2), m, float(prec), float(acc.mean())); break
        if best: break
    if not best: best = (.99, .3, float((pred[(conf >= .99)] == y[(conf >= .99)]).mean()) if (conf >= .99).any() else 0.0, float((conf >= .99).mean()))
    c0, m0 = best[0], best[1]; pc = {}
    for cls in range(k):
        sel = (pred == cls) & (conf >= c0) & (margin >= m0)
        if sel.sum() >= 5 and (pred[sel] == y[sel]).mean() < target_precision:
            for c in np.arange(c0, .999, .01):
                s2 = (pred == cls) & (conf >= c) & (margin >= m0)
                if s2.sum() >= 3 and (pred[s2] == y[s2]).mean() >= target_precision: pc[str(cls)] = round(float(c), 2); break
            else: pc[str(cls)] = .99
    return {"conf_threshold": c0, "margin_threshold": m0, "oof_accepted_precision": round(best[2], 4), "oof_coverage": round(best[3], 4), "per_class_threshold": pc}

# ------------------------------------------------------------------ 4. TensorFlow part
def load_tf(): import tensorflow as tf; return tf
def decode(tf, paths, y, train, bs=32, k=38):
    def load(p, l): im = tf.image.resize(tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False), [SIZE, SIZE]); im.set_shape([SIZE, SIZE, 3]); return im / 255., l
    ds = tf.data.Dataset.from_tensor_slices((paths, y)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if train:   # CLASS BALANCE: every class is drawn with equal probability, so rare classes are not drowned out
        per = [ds.filter(lambda p, l, c=c: tf.equal(l, c)).repeat() for c in range(k) if (y == c).any()]
        ds = tf.data.Dataset.sample_from_datasets(per, weights=[1.0 / len(per)] * len(per), seed=SEED)
    return ds.batch(bs).prefetch(tf.data.AUTOTUNE)

def build(tf, name, k):
    kr = tf.keras; inp = kr.Input((SIZE, SIZE, 3))                                   # web feeds RGB in [0,1] (/255), same as the shipped TFLite
    aug = kr.Sequential([kr.layers.RandomRotation(.08), kr.layers.RandomZoom(.15), kr.layers.RandomTranslation(.08, .08),
                         kr.layers.RandomContrast(.2), kr.layers.RandomBrightness(.15, value_range=(0, 1))])   # no horizontal flip: handedness matters
    x = aug(inp)
    spec = {"mobilenetv2": (kr.applications.MobileNetV2, lambda t: t * 2 - 1), "efficientnetb0": (kr.applications.EfficientNetB0, lambda t: t * 255.),
            "convnexttiny": (kr.applications.ConvNeXtTiny, lambda t: t * 255.)}[name]
    base = spec[0](include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3)); x = base(kr.layers.Lambda(spec[1])(x))
    x = kr.layers.Dropout(.3)(kr.layers.GlobalAveragePooling2D()(x)); out = kr.layers.Dense(k, activation="softmax")(x)
    return kr.Model(inp, out), base

def train_model(tf, name, tr, va, k, ytr, epochs_head=5, epochs_ft=30, fixed_epochs=None):
    kr = tf.keras; m, base = build(tf, name, k); steps = int(np.ceil(len(ytr) / 32)); loss = kr.losses.SparseCategoricalCrossentropy()
    cb = [kr.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"), kr.callbacks.ReduceLROnPlateau(patience=2, factor=.5)] if va is not None else []
    base.trainable = False; m.compile(kr.optimizers.Adam(1e-3), loss, ["accuracy"]); m.fit(tr, steps_per_epoch=steps, epochs=epochs_head, validation_data=va, verbose=2)
    base.trainable = True
    for l in base.layers:
        if isinstance(l, kr.layers.BatchNormalization): l.trainable = False
    m.compile(kr.optimizers.Adam(1e-4), loss, ["accuracy"]); h = m.fit(tr, steps_per_epoch=steps, epochs=fixed_epochs or epochs_ft, validation_data=va, callbacks=cb, verbose=2)
    return m, (int(np.argmin(h.history["val_loss"])) + 1 if va is not None else fixed_epochs)

def run(a):
    tf = load_tf(); os.makedirs(a.out, exist_ok=True); classes, paths, y = index_images(a.data); k = len(classes); print(k, "classes", len(paths), "images")
    signer = None
    if a.meta:
        import pandas as pd; m = pd.read_csv(a.meta); mp = dict(zip(m["path"], m["signer"])); signer = np.array([mp.get(os.path.relpath(p, a.data), "?") for p in paths])
    g, conflict, rep = build_groups(paths, y, signer); keep = ~conflict; paths, y, g = paths[keep], y[keep], g[keep]; print("leakage audit:", rep)
    rest, test, folds = holdout_and_cv(y, g, a.folds); oof = {b: np.zeros((len(y), k), np.float32) for b in a.backbones}; fold_acc = {b: [] for b in a.backbones}; epochs = {b: [] for b in a.backbones}
    for fi, (tr, va) in enumerate(folds):
        tri, vai = tr, va; assert not set(g[tri]) & set(g[vai]), "LEAK between train and validation groups"
        for b in a.backbones:
            print(f"== fold {fi + 1}/{len(folds)} {b}"); m, ep = train_model(tf, b, decode(tf, paths[tri], y[tri], True, k=k), decode(tf, paths[vai], y[vai], False), k, y[tri]); epochs[b].append(ep)
            oof[b][vai] = m.predict(decode(tf, paths[vai], y[vai], False), verbose=0); fold_acc[b].append(float((oof[b][vai].argmax(1) == y[vai]).mean()))
    seen = np.zeros(len(y), bool); seen[np.concatenate([v for _, v in folds])] = True; scores = {}
    for b in a.backbones: scores[b] = float((oof[b][seen].argmax(1) == y[seen]).mean())
    ens = sum(oof.values()) / len(oof); scores["ensemble"] = float((ens[seen].argmax(1) == y[seen]).mean()); print("OOF accuracy:", scores)
    use = max(scores, key=scores.get); P = ens if use == "ensemble" else oof[use]; members = a.backbones if use == "ensemble" else [use]
    T = fit_temperature(P[seen], y[seen]); Pc = apply_T(P[seen], T); thr = choose_thresholds(Pc, y[seen], a.target_precision, k)
    final = []; ptest = 0
    for b in members:                                           # retrain on all CV data, evaluate ONCE on the untouched grouped test set
        m, _ = train_model(tf, b, decode(tf, paths[rest], y[rest], True, k=k), None, k, y[rest], fixed_epochs=int(np.median(epochs[b])) + 5); final.append((b, m))
        ptest = ptest + m.predict(decode(tf, paths[test], y[test], False), verbose=0) / len(members)
    pt = apply_T(ptest, T); pred = pt.argmax(1); from sklearn.metrics import f1_score, confusion_matrix
    srt = np.sort(pt, 1); acc_mask = (srt[:, -1] >= thr["conf_threshold"]) & (srt[:, -1] - srt[:, -2] >= thr["margin_threshold"])
    lab = json.load(open(a.labels)) if a.labels else None; order = [str(c) for c in (lab["class_order"] if lab else classes)]
    bn = [lab["labels_bn"][order.index(c)] if lab and c in order else c for c in classes]; en = [lab["labels_en"][order.index(c)] if lab and c in order else c for c in classes]
    pc = per_class(y[seen], P[seen].argmax(1), k)
    for i, d in enumerate(pc): d.update(classNo=classes[i], bn=bn[i], en=en[i])
    report = {"data_audit": rep, "cv": {"folds": len(folds), "mean_accuracy": float(np.mean(fold_acc[members[0]])) if use != "ensemble" else scores["ensemble"], "std_accuracy": float(np.std(fold_acc[members[0]])), "backbone_oof": scores, "chosen": use},
              "per_class": pc, "test": {"images": int(len(test)), "accuracy": float((pred == y[test]).mean()), "macro_f1": float(f1_score(y[test], pred, average="macro")),
              "accepted_coverage": float(acc_mask.mean()), "accepted_accuracy": float((pred[acc_mask] == y[test][acc_mask]).mean()) if acc_mask.any() else None,
              "per_class": per_class(y[test], pred, k), "confusion_matrix": confusion_matrix(y[test], pred, labels=list(range(k))).tolist()}}
    json.dump(report, open(os.path.join(a.out, "cv-report.json"), "w"), ensure_ascii=False)
    json.dump({"calibrated": True, "temperature": T, **thr, "target_precision": a.target_precision}, open(os.path.join(a.out, "reliability.json"), "w"))
    mods = []
    for b, m in final:
        f = f"signaura-{b}-fp32.tflite"; open(os.path.join(a.out, f), "wb").write(tf.lite.TFLiteConverter.from_keras_model(m).convert()); mods.append({"name": b, "file": f})
    json.dump({"models": mods, "labels": "signaura-labels.json", "reliability": "reliability.json", "report": "cv-report.json"}, open(os.path.join(a.out, "manifest.json"), "w"))
    json.dump({"class_order": [int(c) if c.isdigit() else c for c in classes], "labels_bn": bn, "labels_en": en}, open(os.path.join(a.out, "signaura-labels.json"), "w"), ensure_ascii=False)
    print(f"TEST accuracy {report['test']['accuracy']*100:.2f}%  macro-F1 {report['test']['macro_f1']*100:.1f}%  accepted-only accuracy {report['test']['accepted_accuracy']}  coverage {report['test']['accepted_coverage']:.2f}")
    print("Copy everything in", a.out, "into the website's models/ folder (replace manifest.json, reliability.json, cv-report.json).")

# ------------------------------------------------------------------ selftest (no TensorFlow / dataset needed)
def selftest():
    import tempfile; from PIL import Image
    rng = np.random.default_rng(0); d = tempfile.mkdtemp(); K, per = 4, 30; base = {}
    for c in range(K):
        os.makedirs(f"{d}/{c}")
        for i in range(per):
            a = rng.integers(0, 255, (32, 32, 3), np.uint8); base[(c, i)] = a; Image.fromarray(a).save(f"{d}/{c}/{i}.png")
    for i in range(5): Image.fromarray(base[(1, i)]).save(f"{d}/1/dup{i}.png")                   # exact duplicates inside a class
    Image.fromarray(base[(0, 0)]).save(f"{d}/2/conflict.png")                                      # same picture, different label
    classes, paths, y = index_images(d); g, conflict, rep = build_groups(paths, y); print(rep)
    assert rep["label_conflict_images_removed"] >= 2 and rep["images_in_multi_image_groups"] >= 12
    keep = ~conflict; paths, y, g = paths[keep], y[keep], g[keep]
    rest, test, folds = holdout_and_cv(y, g, 3); assert not set(g[rest]) & set(g[test]), "test leak"
    for tr, va in folds: assert not set(g[tr]) & set(g[va]) and not set(tr) & set(test) and not set(va) & set(test), "cv leak"
    assert abs(len(test) / len(y) - .2) < .08; print("splits ok: test", len(test), "cv folds", [len(v) for _, v in folds])
    P = np.full((600, 3), .05); yy = rng.integers(0, 3, 600); P[np.arange(600), yy] = .9; wrong = rng.random(600) < .1
    P[wrong] = [.4, .35, .25]; P /= P.sum(1, keepdims=True); T = fit_temperature(P, yy); th = choose_thresholds(apply_T(P, T), yy, .98, 3)
    print("temperature", T, th); assert th["oof_accepted_precision"] >= .98
    print("per-class", per_class(yy, P.argmax(1), 3)[0]); print("SELFTEST OK")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", default="out"); ap.add_argument("--meta"); ap.add_argument("--labels", default="../models/signaura-rsbdsl38-labels-v1.json")
    ap.add_argument("--backbones", nargs="+", default=["mobilenetv2", "efficientnetb0"]); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--target-precision", dest="target_precision", type=float, default=.98)
    ap.add_argument("--selftest", action="store_true"); a = ap.parse_args(); selftest() if a.selftest else run(a)
