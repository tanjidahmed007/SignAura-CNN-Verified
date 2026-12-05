# SignAura — Bengali Sign-to-Text (English + বাংলা)

Static website, no build. Letters (photo / camera): hand check -> CNN -> 4 safety checks -> VERIFIED / NOT SURE / NO HAND.
Words (video / camera): MediaPipe hands+pose -> 32-frame window -> temporal CNN (after you train it).
Result language toggle: English | বাংলা (every class has both). 3D hand: hero + live "mirror" driven by real landmarks.

## Run
    python3 -m http.server 8000    # then http://localhost:8000   (camera needs localhost/HTTPS; first load needs internet)

## What works out of the box
- Letters: 38 static classes via the bundled RSBdSL38 TFLite CNN (CC BY-NC 4.0). Many-photo upload, drag & drop, live camera with 4-frame stability, CSV export,
  self-scoring if files are named `12_photo.jpg`.
- Words mode: landmark capture works, but it needs a trained word model (none is bundled): see below.

## Training (Colab GPU) — training/SignAura_Colab.ipynb
1. `eda.py` -> models/eda-report.json (class balance, size, brightness, sharpness, duplicates, hand-detection rate; shown in "Know your data").
2. `cnn_cv_pipeline.py` (letters): leakage audit, grouped class-stratified 5-fold CV, balanced sampling, MobileNetV2 + EfficientNetB0, class-wise accuracy,
   calibration + abstain thresholds, one final test, TFLite export -> manifest.json, reliability.json, cv-report.json.
3. `train_sequence_cnn.py` (words): same rigour for video clips (CNN: dilated temporal Conv1D + 2D-CNN, Bi-GRU optional; groups by signer or file base-name; TFLite checked against Keras)
   -> signaura-words-*.tflite, words-*.json; fill labels_template.csv (folder,bn,en) to get English + Bangla word names.
Copy outputs into models/. Frame features in training/train_sequence_cnn.py and js/sequence.js are identical (parity-tested).
No accuracy is promised: only the printed TEST line (grouped, untouched until the end) counts.

## Verified here vs not verified
Verified in a sandbox: EDA, split/leakage/calibration and sequence-feature logic (selftests), Python<->JS feature parity, decision-layer unit test, JS syntax.
NOT run here (no dataset/GPU/network/browser): any model training, TFLite export of the word model, and the pages in a real browser.

## Deploy: git push -> live website (GitHub Pages, HTTPS so the camera works)
    git init && git add . && git commit -m "SignAura" && git branch -M main
    git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main
Then on GitHub: Settings -> Pages -> Source: "GitHub Actions". Address: https://<you>.github.io/<repo>/
(.github/workflows/pages.yml publishes the folder on every push; no build step.)
