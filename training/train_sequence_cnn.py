"""
SignAura WORD model (BdSLW60 / IsharaKhobor style videos): MediaPipe hands+pose -> 144 features/frame -> 32-frame window
-> CNN (dilated temporal Conv1D / 2D-CNN; Bi-GRU optional) -> softmax. Leak-free grouped CV, balanced sampling, class-wise accuracy, calibration, TFLite export.

    python train_sequence_cnn.py --videos /path/BdSLW60 --hand-task hand_landmarker.task --pose-task pose_landmarker_lite.task --out out_words \
        [--meta signers.csv] [--group-regex "^(.*?)(?:_aug\\d*)?\\.[^.]+$"] [--labels-csv labels.csv]
    python train_sequence_cnn.py --selftest
Model files: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
             https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
VIDEOS: one sub-folder per word. GROUPS: clips of the same signer/session/augmentation must never be split across train and test:
give --meta (path,signer) if you have signers, else clips are grouped by --group-regex (capture group 1 = base name) + identical files.
Frame features MUST stay identical to website js/sequence.js (frame_features / resample).
"""
import os, re, sys, json, glob, argparse, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_cv_pipeline import holdout_and_cv, fit_temperature, apply_T, choose_thresholds, per_class, DSU

T, F, POSE_IDX, SEED = 32, 144, [11, 12, 13, 14, 15, 16], 42

# ---------------------------------------------------------------- features (mirror of js/sequence.js)
def frame_features(hands, pose):
    """hands: list of (21,3) arrays; pose: (33,3) array or None -> (144,) float32, ok flag. Coordinates are shoulder-centred, shoulder-width scaled."""
    f = np.zeros(F, np.float32)
    if pose is None: return f, False
    l, r = pose[11], pose[12]; c = (l + r) / 2; sc = max(float(np.hypot(*(l[:2] - r[:2]))), 1e-3)
    for k, h in enumerate(sorted(hands, key=lambda h: h[0][0])[:2]): f[k * 63:(k + 1) * 63] = ((np.asarray(h)[:21] - c) / sc).reshape(-1)
    f[126:144] = ((pose[POSE_IDX] - c) / sc).reshape(-1); return f, True

def resample(frames, n=T):
    m = len(frames); idx = [0] * n if m == 1 else [int(round(i * (m - 1) / (n - 1))) for i in range(n)]   # JS Math.round == round-half-up
    return np.stack([frames[j] for j in idx]).astype(np.float32)

def rround(x): return int(np.floor(x + .5))
def resample_js(frames, n=T):                                    # exact JS rounding, used for parity
    m = len(frames); idx = [0] * n if m == 1 else [rround(i * (m - 1) / (n - 1)) for i in range(n)]; return np.stack([frames[j] for j in idx]).astype(np.float32)

def augment(seq, rng):
    x = seq.copy().reshape(len(seq), 48, 3); ang = rng.normal(0, .12); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    nz = (x != 0).any(2, keepdims=True); x[..., :2] = x[..., :2] @ R.T; x *= rng.uniform(.9, 1.1); x += rng.normal(0, .02, x.shape).astype(np.float32); x *= nz     # keep missing hands at 0
    drop = rng.random(len(x)) < .08; x[drop] = x[max(0, np.argmax(drop) - 1)] if drop.any() else x[drop]; return x.reshape(len(seq), F)

def temporal(frames, rng, train):
    n = len(frames)
    if train and n > 8: a = int(rng.integers(0, max(1, int(n * .15)))); b = n - int(rng.integers(0, max(1, int(n * .15)))); frames = frames[a:max(a + 4, b)]
    s = resample(list(frames)); return augment(s, rng) if train else s

# ---------------------------------------------------------------- extraction (mediapipe tasks, IMAGE mode: no state leaks between clips)
def extract(path, hl, pl, step=2):
    import cv2, mediapipe as mp
    cap = cv2.VideoCapture(path); fr, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok: break
        if i % step == 0:
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)); hs = [np.array([[p.x, p.y, p.z] for p in h]) for h in hl.detect(img).hand_landmarks]
            pr = pl.detect(img).pose_landmarks; f, ok2 = frame_features(hs, np.array([[p.x, p.y, p.z] for p in pr[0]]) if pr else None)
            if ok2: fr.append(f)
        i += 1
    cap.release(); return np.stack(fr) if fr else np.zeros((0, F), np.float32)

def index_videos(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))); paths, y = [], []
    for ci, c in enumerate(classes):
        for p in sorted(glob.glob(os.path.join(root, c, "*"))):
            if p.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")): paths.append(p); y.append(ci)
    return classes, np.array(paths), np.array(y)

def make_groups(paths, root, meta=None, rx=None):
    d = DSU(len(paths)); first = {}
    for i, p in enumerate(paths): d.u(first.setdefault(hashlib.sha1(open(p, "rb").read()).hexdigest(), i), i)          # identical files
    key = None
    if meta: import pandas as pd; m = dict(zip(*pd.read_csv(meta)[["path", "signer"]].values.T)); key = [str(m.get(os.path.relpath(p, root), "?")) for p in paths]
    elif rx: key = [(re.match(rx, os.path.basename(p)) or [None, os.path.basename(p)])[1] for p in paths]
    if key:
        f2 = {}; [d.u(f2.setdefault(k, i), i) for i, k in enumerate(key)]
    g = np.array([d.f(i) for i in range(len(paths))]); return np.unique(g, return_inverse=True)[1]

# ---------------------------------------------------------------- model + training
def build(tf, arch, k):
    """CNN-first. tcn = dilated residual temporal CNN over the 32 frames; cnn2d = 2D CNN over the (time x feature) map.
    bigru / bilstm remain available as optional baselines (unrolled so they also run in tfjs-tflite)."""
    kr = tf.keras; L = kr.layers; x = inp = kr.Input((T, F))
    if arch == "tcn":
        x = L.Conv1D(128, 1, padding="same")(x)
        for d in (1, 2, 4, 8):                                                             # receptive field covers the whole 32-frame window
            r = x; y = L.BatchNormalization()(L.Conv1D(128, 3, padding="same", dilation_rate=d, activation="relu")(x)); y = L.SpatialDropout1D(.15)(y)
            x = L.Activation("relu")(L.Add()([r, L.Conv1D(128, 3, padding="same", dilation_rate=d)(y)]))
        x = L.Concatenate()([L.GlobalAveragePooling1D()(x), L.GlobalMaxPooling1D()(x)])
    elif arch == "cnn2d":
        x = L.Reshape((T, F, 1))(x)
        for f in (32, 64, 128): x = L.MaxPooling2D((2, 2))(L.BatchNormalization()(L.Conv2D(f, 3, padding="same", activation="relu")(x)))
        x = L.GlobalAveragePooling2D()(x)
    else:
        R = {"bigru": L.GRU, "bilstm": L.LSTM}[arch]; x = L.Dropout(.3)(L.Bidirectional(R(128, return_sequences=True, unroll=True))(x)); x = L.Bidirectional(R(64, unroll=True))(x)
    return kr.Model(inp, L.Dense(k, activation="softmax")(L.Dropout(.3)(x)))

def balanced_gen(frames, y, k, rng, bs=32, steps=100):
    byc = [np.where(y == c)[0] for c in range(k) if (y == c).any()]
    def g():
        for _ in range(steps):
            cl = rng.integers(0, len(byc), bs); ix = [rng.choice(byc[c]) for c in cl]; yield np.stack([temporal(frames[i], rng, True) for i in ix]), y[ix]
    return g

def fit(tf, arch, frames, y, k, vi=None, epochs=60, rng=None):
    rng = rng or np.random.default_rng(SEED); m = build(tf, arch, k); m.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", ["accuracy"])
    tr = np.array([i for i in range(len(y)) if vi is None or i not in set(vi)]); ft = [frames[i] for i in tr]; steps = max(10, len(tr) // 32)
    ds = tf.data.Dataset.from_generator(balanced_gen(ft, y[tr], k, rng, 32, steps), output_signature=(tf.TensorSpec((None, T, F), tf.float32), tf.TensorSpec((None,), tf.int64))).repeat()
    val = None if vi is None else (np.stack([temporal(frames[i], rng, False) for i in vi]), y[vi]); cb = [tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True), tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=.5)] if val else []
    h = m.fit(ds, steps_per_epoch=steps, epochs=epochs, validation_data=val, callbacks=cb, verbose=2); return m, (int(np.argmin(h.history["val_loss"])) + 1 if val else epochs)

def predict(m, frames, idx): return m.predict(np.stack([temporal(frames[i], np.random.default_rng(0), False) for i in idx]), verbose=0)

def run(a):
    import tensorflow as tf, mediapipe as mp; from mediapipe.tasks import python as mpt; from mediapipe.tasks.python import vision
    os.makedirs(a.out, exist_ok=True); classes, paths, y = index_videos(a.videos); k = len(classes); print(k, "words", len(paths), "videos")
    cache = os.path.join(a.out, "landmarks.npz")
    if os.path.exists(cache): z = np.load(cache, allow_pickle=True); frames = list(z["frames"])
    else:
        hl = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=a.hand_task), running_mode=vision.RunningMode.IMAGE, num_hands=2))
        pl = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=a.pose_task), running_mode=vision.RunningMode.IMAGE))
        frames = [extract(p, hl, pl) for p in paths]; np.savez(cache, frames=np.array(frames, dtype=object))
    keep = np.array([len(f) >= 8 for f in frames]); print("videos with usable pose+frames:", int(keep.sum()), "/", len(keep))
    paths, y, frames = paths[keep], y[keep], [f for f, kp in zip(frames, keep) if kp]; g = make_groups(paths, a.videos, a.meta, a.group_regex)
    rest, test, folds = holdout_and_cv(y, g, a.folds); oof = {r: np.zeros((len(y), k), np.float32) for r in a.archs}; seen = np.zeros(len(y), bool); ep = {r: [] for r in a.archs}; fold_acc = {r: [] for r in a.archs}
    for fi, (tr, va) in enumerate(folds):
        assert not set(g[tr]) & set(g[va]) and not set(g[tr]) & set(g[test]), "LEAK"
        for r in a.archs:
            print(f"== fold {fi + 1}/{len(folds)} {r}"); m, e = fit(tf, r, frames, y, k, vi=va); ep[r].append(e); oof[r][va] = predict(m, frames, va); fold_acc[r].append(float((oof[r][va].argmax(1) == y[va]).mean())); seen[va] = True
    scores = {r: float((oof[r][seen].argmax(1) == y[seen]).mean()) for r in a.archs}; use = max(scores, key=scores.get); print("OOF accuracy", scores, "->", use)
    P = oof[use][seen]; T_ = fit_temperature(P, y[seen]); thr = choose_thresholds(apply_T(P, T_), y[seen], a.target_precision, k)
    m, _ = fit(tf, use, frames, y, k, vi=None, epochs=int(np.median(ep[use])) + 5, rng=np.random.default_rng(SEED + 1)); pt = apply_T(predict(m, frames, test), T_); pred = pt.argmax(1)
    from sklearn.metrics import f1_score, confusion_matrix
    lab = {}
    if a.labels_csv: import pandas as pd; lab = {str(r.folder): (r.bn, r.en) for r in pd.read_csv(a.labels_csv).itertuples()}
    else: open(os.path.join(a.out, "labels_template.csv"), "w", encoding="utf-8").write("folder,bn,en\n" + "\n".join(f"{c},{c},{c}" for c in classes)); print("wrote labels_template.csv: fill bn/en columns and rerun export")
    bn = [lab.get(c, (c, c))[0] for c in classes]; en = [lab.get(c, (c, c))[1] for c in classes]; pc = per_class(y[seen], P.argmax(1), k)
    for i, d in enumerate(pc): d.update(name=classes[i], bn=bn[i], en=en[i])
    srt = np.sort(pt, 1); acc = (srt[:, -1] >= thr["conf_threshold"]) & (srt[:, -1] - srt[:, -2] >= thr["margin_threshold"])
    rep = {"cv": {"folds": len(folds), "mean_accuracy": float(np.mean(fold_acc[use])), "std_accuracy": float(np.std(fold_acc[use])), "arch_oof": scores, "chosen": use}, "per_class": pc,
           "test": {"videos": int(len(test)), "accuracy": float((pred == y[test]).mean()), "macro_f1": float(f1_score(y[test], pred, average="macro")), "accepted_coverage": float(acc.mean()),
                    "accepted_accuracy": float((pred[acc] == y[test][acc]).mean()) if acc.any() else None, "per_class": per_class(y[test], pred, k), "confusion_matrix": confusion_matrix(y[test], pred, labels=list(range(k))).tolist()}}
    json.dump(rep, open(os.path.join(a.out, "words-report.json"), "w"), ensure_ascii=False); json.dump({"calibrated": True, "temperature": T_, **thr}, open(os.path.join(a.out, "words-reliability.json"), "w"))
    json.dump({"classes": classes, "bn": bn, "en": en}, open(os.path.join(a.out, "signaura-words-labels.json"), "w"), ensure_ascii=False)
    f = f"signaura-words-{use}-fp32.tflite"; blob = tf.lite.TFLiteConverter.from_keras_model(m).convert(); open(os.path.join(a.out, f), "wb").write(blob)
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors(); xs = np.stack([temporal(frames[i], np.random.default_rng(0), False) for i in test[:5]]); worst = 0
    for x in xs: it.set_tensor(it.get_input_details()[0]["index"], x[None]); it.invoke(); worst = max(worst, float(np.abs(it.get_tensor(it.get_output_details()[0]["index"]) - m.predict(x[None], verbose=0)).max()))
    assert worst < 1e-3, f"TFLite output differs from Keras by {worst}"; print("TFLite matches Keras, max diff", worst)
    man = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {"models": [], "labels": "signaura-rsbdsl38-labels-v1.json", "reliability": "reliability.json", "report": "cv-report.json"}
    man["sequence"] = {"file": f, "labels": "signaura-words-labels.json", "reliability": "words-reliability.json", "report": "words-report.json"}; json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(f"WORDS TEST accuracy {rep['test']['accuracy']*100:.2f}%  macro-F1 {rep['test']['macro_f1']*100:.1f}%  accepted-only {rep['test']['accepted_accuracy']}  coverage {rep['test']['accepted_coverage']:.2f}")

# ---------------------------------------------------------------- selftest + JS parity fixture
def selftest():
    rng = np.random.default_rng(0); pose = rng.random((33, 3)).astype(np.float32); pose[11] = [.4, .5, 0]; pose[12] = [.6, .5, 0]
    hands = [rng.random((21, 3)).astype(np.float32), rng.random((21, 3)).astype(np.float32)]; f, ok = frame_features(hands, pose); assert ok and f.shape == (F,)
    assert np.allclose(frame_features(hands, pose)[0][126:129], (pose[11] - (pose[11] + pose[12]) / 2) / .2, atol=1e-5)
    f0, ok0 = frame_features(hands, None); assert not ok0 and not f0.any()
    fr = [rng.random(F).astype(np.float32) for _ in range(50)]; s = resample(fr); assert s.shape == (T, F) and np.allclose(s[0], fr[0]) and np.allclose(s[-1], fr[-1])
    a = augment(s, rng); assert a.shape == s.shape; one = frame_features([hands[0]], pose)[0]; aug1 = augment(np.stack([one] * T), rng); assert not aug1[:, 63:126].any(), "missing hand must stay zero"
    g = make_groups_by_names(["a_aug1.mp4", "a.mp4", "b.mp4"]); assert g[0] == g[1] != g[2]
    json.dump({"hands": [h.tolist() for h in hands], "pose": pose.tolist(), "features": f.tolist(), "frames": [x.tolist() for x in fr[:7]], "resampled": resample_js([x for x in fr[:7]]).tolist()}, open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "sa_parity.json"), "w"))
    print("SEQUENCE SELFTEST OK (parity fixture written to $TMPDIR/sa_parity.json)")

def make_groups_by_names(names, rx=r"^(.*?)(?:_aug\d*)?\.[^.]+$"):
    d = DSU(len(names)); f = {}; [d.u(f.setdefault(re.match(rx, n)[1], i), i) for i, n in enumerate(names)]; return np.unique([d.f(i) for i in range(len(names))], return_inverse=True)[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--videos"); ap.add_argument("--hand-task", dest="hand_task"); ap.add_argument("--pose-task", dest="pose_task"); ap.add_argument("--out", default="out_words")
    ap.add_argument("--meta"); ap.add_argument("--group-regex", dest="group_regex", default=r"^(.*?)(?:_aug\d*)?\.[^.]+$"); ap.add_argument("--labels-csv", dest="labels_csv"); ap.add_argument("--manifest", default="../models/manifest.json")
    ap.add_argument("--archs", nargs="+", default=["tcn", "cnn2d"]); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--target-precision", dest="target_precision", type=float, default=.98); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(); selftest() if a.selftest else run(a)
