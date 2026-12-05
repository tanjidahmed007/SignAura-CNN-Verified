"""
SignAura EDA: class balance, image size/aspect, brightness, sharpness, duplicates/label conflicts, hand-detection rate, video stats.
    python eda.py --images /path/RSBdSL38 [--videos /path/BdSLW60] [--hand-task hand_landmarker.task] --out out
    python eda.py --selftest
Writes out/eda-report.json (copy to the website's models/) and out/eda_plots/*.png (needs matplotlib).
"""
import os, sys, json, argparse, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cnn_cv_pipeline import index_images, build_groups

def hist(v, bins=20):
    c, e = np.histogram(np.asarray(v, float), bins=bins); return {"edges": [float(x) for x in e], "counts": [int(x) for x in c]}

def image_stats(path):
    from PIL import Image
    im = Image.open(path); w, h = im.size; g = np.asarray(im.convert("L").resize((256, int(256 * h / w)) if w >= h else (int(256 * w / h), 256)), np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return w, h, float(g.mean()), float(lap.var())

def hand_rate(paths, task, n=400):
    import mediapipe as mp; from mediapipe.tasks import python as mpt; from mediapipe.tasks.python import vision
    hl = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=task), running_mode=vision.RunningMode.IMAGE, num_hands=1))
    idx = np.random.default_rng(0).choice(len(paths), min(n, len(paths)), replace=False); hit = 0
    for i in idx: hit += bool(hl.detect(mp.Image.create_from_file(paths[i])).hand_landmarks)
    return hit / len(idx)

def video_stats(root):
    import cv2
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))); per, dur, fps, frames, res = [], [], [], [], []
    for c in classes:
        vids = [p for p in glob.glob(os.path.join(root, c, "*")) if p.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm"))]; per.append({"name": c, "count": len(vids)})
        for p in vids[:50]:
            cap = cv2.VideoCapture(p); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); f = cap.get(cv2.CAP_PROP_FPS) or 0; frames.append(n); fps.append(f); dur.append(n / f if f else 0); res.append((int(cap.get(3)), int(cap.get(4)))); cap.release()
    cnt = [p["count"] for p in per]
    return {"videos": int(sum(cnt)), "classes": len(per), "imbalance_ratio": float(max(cnt) / max(1, min(cnt))), "per_class": per, "hist": {"duration_s": hist(dur), "frames": hist(frames)}, "median_fps": float(np.median(fps)), "resolutions": sorted({f"{w}x{h}" for w, h in res})[:8]}

def run(a):
    os.makedirs(a.out, exist_ok=True); out = {}
    if a.images:
        classes, paths, y = index_images(a.images); cnt = np.bincount(y, minlength=len(classes)); bad = 0; S = []
        for p in paths:
            try: S.append(image_stats(p))
            except Exception: bad += 1
        S = np.array(S); g, conflict, leak = build_groups(paths, y)
        out = {"images": int(len(paths)), "classes": len(classes), "corrupt_files": bad, "imbalance_ratio": float(cnt.max() / max(1, cnt.min())), "median_class_count": float(np.median(cnt)),
               "per_class": [{"name": c, "count": int(n)} for c, n in zip(classes, cnt)], "size": {"median_w": int(np.median(S[:, 0])), "median_h": int(np.median(S[:, 1])), "min_w": int(S[:, 0].min()), "max_w": int(S[:, 0].max())},
               "hist": {"brightness": hist(S[:, 2]), "blur": hist(np.log1p(S[:, 3])), "aspect": hist(S[:, 0] / S[:, 1])}, "leakage": leak,
               "hand_detect_rate": hand_rate(paths, a.hand_task) if a.hand_task else None,
               "notes": {"brightness": "Mean grey level per image (0 dark - 255 bright). Very dark/bright tails hurt hand detection.", "blur": "log(1 + variance of Laplacian). Left tail = blurry images; consider removing or flagging.", "aspect": "width / height. Mixed ratios are squashed to 224x224 by the CNN; keep train and web preprocessing identical."}}
    if a.videos: out["videos"] = video_stats(a.videos)
    json.dump(out, open(os.path.join(a.out, "eda-report.json"), "w"), ensure_ascii=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; d = os.path.join(a.out, "eda_plots"); os.makedirs(d, exist_ok=True)
        if "per_class" in out:
            plt.figure(figsize=(11, 4)); plt.bar([p["name"] for p in out["per_class"]], [p["count"] for p in out["per_class"]], color="#c0243f"); plt.xticks(rotation=90); plt.title("Images per class"); plt.tight_layout(); plt.savefig(os.path.join(d, "class_balance.png"), dpi=130); plt.close()
            for k in ("brightness", "blur", "aspect"):
                h = out["hist"][k]; plt.figure(figsize=(6, 3)); plt.bar(h["edges"][:-1], h["counts"], width=np.diff(h["edges"]), align="edge", color="#ff8a5c"); plt.title(k); plt.tight_layout(); plt.savefig(os.path.join(d, k + ".png"), dpi=130); plt.close()
    except ImportError: print("matplotlib not installed: JSON only")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_class", "hist", "videos")}, ensure_ascii=False, indent=1)); print("saved", os.path.join(a.out, "eda-report.json"))

def selftest():
    import tempfile; from PIL import Image
    d = tempfile.mkdtemp(); rng = np.random.default_rng(1)
    for c, n in (("0", 12), ("1", 6)):
        os.makedirs(f"{d}/{c}")
        for i in range(n): Image.fromarray(rng.integers(0, 255, (48 + i, 64, 3), np.uint8)).save(f"{d}/{c}/{i}.png")
    a = argparse.Namespace(images=d, videos=None, hand_task=None, out=tempfile.mkdtemp()); run(a); r = json.load(open(os.path.join(a.out, "eda-report.json")))
    assert r["images"] == 18 and abs(r["imbalance_ratio"] - 2) < 1e-6 and len(r["hist"]["blur"]["counts"]) == 20; print("EDA SELFTEST OK")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images"); ap.add_argument("--videos"); ap.add_argument("--hand-task", dest="hand_task"); ap.add_argument("--out", default="out"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    selftest() if a.selftest else run(a)
