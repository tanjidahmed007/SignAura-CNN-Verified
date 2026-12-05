const VER = "0.10.35", BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VER}`, ASSET = "https://storage.googleapis.com/mediapipe-models";
export const CONNECTIONS = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
let lib = null, fileset = null, hand = null, pose = null, hmode = "VIDEO", pmode = "VIDEO", hl = null, pl = null;
async function boot() { if (!lib) { lib = await import(`${BASE}/vision_bundle.mjs`); fileset = await lib.FilesetResolver.forVisionTasks(`${BASE}/wasm`); } return lib; }
export function loadHandLandmarker() { return hl ||= (async () => { await boot(); hand = await lib.HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: `${ASSET}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` }, runningMode: "VIDEO", numHands: 2, minHandDetectionConfidence: .55, minHandPresenceConfidence: .55, minTrackingConfidence: .55 }); return hand; })().catch(e => { hl = null; throw e; }); }
export function loadPoseLandmarker() { return pl ||= (async () => { await boot(); pose = await lib.PoseLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath: `${ASSET}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task` }, runningMode: "VIDEO", numPoses: 1 }); return pose; })().catch(e => { pl = null; throw e; }); }
export async function setMode(m) { const h = await loadHandLandmarker(); if (hmode !== m) { await h.setOptions({ runningMode: m }); hmode = m; } return h; }
export async function setPoseMode(m) { const p = await loadPoseLandmarker(); if (pmode !== m) { await p.setOptions({ runningMode: m }); pmode = m; } return p; }
// letters: the hand that is most central/first
export const detectVideo = (h, v, t) => h.detectForVideo(v, t).landmarks[0] || null;
export const detectImage = (h, src) => h.detect(src).landmarks[0] || null;
// words: both hands + upper-body pose
export const handsVideo = (h, v, t) => h.detectForVideo(v, t).landmarks, poseVideo = (p, v, t) => p.detectForVideo(v, t).landmarks[0] || null;
export const handsImage = (h, s) => h.detect(s).landmarks, poseImage = (p, s) => p.detect(s).landmarks[0] || null;
export function normalizeLandmarks(L) {
  const w = L[0], rel = L.slice(0, 21).map(p => ({ x: p.x - w.x, y: p.y - w.y, z: p.z - w.z })), s = Math.max(...rel.map(p => Math.hypot(p.x, p.y, p.z)), 1e-6), f = new Float32Array(63);
  rel.forEach((p, i) => { f[i * 3] = p.x / s; f[i * 3 + 1] = p.y / s; f[i * 3 + 2] = p.z / s; }); return f;
}
