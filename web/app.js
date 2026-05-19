'use strict';

// ─── ort-web setup ────────────────────────────────────────────────────────────
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';

// ─── DOM refs ─────────────────────────────────────────────────────────────────
const $sourceDrop    = document.getElementById('source-drop');
const $sourcePreview = document.getElementById('source-preview');
const $fileInput     = document.getElementById('file-input');
const $webcamPreview = document.getElementById('webcam-preview');
const $webcamCanvas  = document.getElementById('webcam-canvas');
const $webcamBtn     = document.getElementById('webcam-btn');
const $outputCanvas  = document.getElementById('output-canvas');
const $outputPH      = document.getElementById('output-placeholder');
const $statusBar     = document.getElementById('status-bar');
const $fpsDsp        = document.getElementById('fps-display');
const $backendBadge  = document.getElementById('backend-badge');

// ─── Global state ─────────────────────────────────────────────────────────────
let sessions   = {};   // { F, M, W, G }
let sourceData = null; // { feature3d, x_c_s, R_s, x_s }  pre-computed from source img
let webcamStream = null;
let running    = false;
let frameReq   = null;

// FPS tracking
let lastFrameTime = 0;
let fpsSmooth     = 0;

// ─── Utilities ────────────────────────────────────────────────────────────────

function setStatus(msg) { $statusBar.textContent = msg; $statusBar.classList.remove('hidden'); }
function clearStatus()  { $statusBar.classList.add('hidden'); }

async function fetchWithProgress(url, barId, pctId) {
  const bar = document.getElementById(barId);
  const pct = document.getElementById(pctId);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Fetch failed: ${url} (${resp.status})`);
  const total = parseInt(resp.headers.get('Content-Length') || '0');
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    if (total) {
      const p = loaded / total;
      bar.style.width = (p * 100).toFixed(1) + '%';
      pct.textContent  = (p * 100).toFixed(0) + '%';
    }
  }
  bar.style.width = '100%';
  bar.classList.add('done');
  pct.textContent = '100%';
  // Concat chunks into one ArrayBuffer
  const buf = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return buf.buffer;
}

async function loadSession(name, barId, pctId, backend) {
  setStatus(`Loading ${name}...`);
  const url = `/onnx/${name}.onnx`;
  const buf = await fetchWithProgress(url, barId, pctId);
  const opts = { executionProviders: [backend, 'wasm'], graphOptimizationLevel: 'all' };
  return await ort.InferenceSession.create(buf, opts);
}

// ─── Math helpers (pure JS, no deps) ──────────────────────────────────────────

function softmax(arr, len) {
  let max = -Infinity;
  for (let i = 0; i < len; i++) if (arr[i] > max) max = arr[i];
  let sum = 0;
  const e = new Float32Array(len);
  for (let i = 0; i < len; i++) { e[i] = Math.exp(arr[i] - max); sum += e[i]; }
  for (let i = 0; i < len; i++) e[i] /= sum;
  return e;
}

// pitch/yaw/roll: Float32Array [66]  -> scalar degree
function headposeToDegree(logits) {
  const sm = softmax(logits, 66);
  let deg = 0;
  for (let i = 0; i < 66; i++) deg += sm[i] * i;
  return deg * 3 - 97.5;
}

// flat row-major 3x3 multiply
function mm3(A, B) {
  return [
    A[0]*B[0]+A[1]*B[3]+A[2]*B[6], A[0]*B[1]+A[1]*B[4]+A[2]*B[7], A[0]*B[2]+A[1]*B[5]+A[2]*B[8],
    A[3]*B[0]+A[4]*B[3]+A[5]*B[6], A[3]*B[1]+A[4]*B[4]+A[5]*B[7], A[3]*B[2]+A[4]*B[5]+A[5]*B[8],
    A[6]*B[0]+A[7]*B[3]+A[8]*B[6], A[6]*B[1]+A[7]*B[4]+A[8]*B[7], A[6]*B[2]+A[7]*B[5]+A[8]*B[8],
  ];
}

function transpose3(A) {
  return [A[0],A[3],A[6], A[1],A[4],A[7], A[2],A[5],A[8]];
}

// Returns flat [9] rotation matrix matching get_rotation_matrix in camera.py
// (= (Rz @ Ry @ Rx)^T)
function getRotationMatrix(pitchDeg, yawDeg, rollDeg) {
  const PI = Math.PI;
  const px = pitchDeg / 180 * PI;
  const py = yawDeg   / 180 * PI;
  const pz = rollDeg  / 180 * PI;
  const cp = Math.cos(px), sp = Math.sin(px);
  const cy = Math.cos(py), sy = Math.sin(py);
  const cr = Math.cos(pz), sr = Math.sin(pz);
  const Rx = [1,0,0,  0,cp,-sp,  0,sp,cp];
  const Ry = [cy,0,sy, 0,1,0,  -sy,0,cy];
  const Rz = [cr,-sr,0, sr,cr,0, 0,0,1];
  return transpose3(mm3(Rz, mm3(Ry, Rx)));
}

// kp [numKp*3] @ R [9] → [numKp*3]
function matmulKpR(kp, R, numKp) {
  const out = new Float32Array(numKp * 3);
  for (let i = 0; i < numKp; i++) {
    const kx = kp[i*3], ky = kp[i*3+1], kz = kp[i*3+2];
    out[i*3]   = kx*R[0] + ky*R[3] + kz*R[6];
    out[i*3+1] = kx*R[1] + ky*R[4] + kz*R[7];
    out[i*3+2] = kx*R[2] + ky*R[5] + kz*R[8];
  }
  return out;
}

// Eqn.2:  x_s = scale * (x_c @ R + exp) + t   (tz clamped to 0)
// All inputs are Float32Arrays from ONNX outputs (batch dim already accounted for, size=1)
// pitch/yaw/roll: [66], t: [3], exp: [63], scale: [1], kp: [63]
function transformKeypoint(pitch, yaw, roll, t, exp, scale, kp) {
  const NUM_KP = 21;
  const pitchDeg = headposeToDegree(pitch);
  const yawDeg   = headposeToDegree(yaw);
  const rollDeg  = headposeToDegree(roll);
  const R = getRotationMatrix(pitchDeg, yawDeg, rollDeg);
  const rotated = matmulKpR(kp, R, NUM_KP);   // x_c @ R
  const scaleVal = scale[0];
  const tx = t[0], ty = t[1];
  const result = new Float32Array(NUM_KP * 3);
  for (let i = 0; i < NUM_KP; i++) {
    result[i*3]   = (rotated[i*3]   + exp[i*3])   * scaleVal + tx;
    result[i*3+1] = (rotated[i*3+1] + exp[i*3+1]) * scaleVal + ty;
    result[i*3+2] = (rotated[i*3+2] + exp[i*3+2]) * scaleVal;  // tz = 0
  }
  return result;  // [63] = [1, 21, 3] flattened
}

// Compose driving kp using SOURCE canonical + DRIVING rotation/exp (non-relative mode):
//   x_d = scale_s * (x_c_s @ R_d + exp_d) + t_d
// x_c_s: canonical kp from source [63]
// R_d: driving rotation [9]
// exp_d: driving expression [63]
// scale_s: source scale scalar
// t_d: driving translation [3]
function composeDrivingKp(x_c_s, R_d, exp_d, scale_s, t_d) {
  const NUM_KP = 21;
  const rotated = matmulKpR(x_c_s, R_d, NUM_KP);
  const result = new Float32Array(NUM_KP * 3);
  for (let i = 0; i < NUM_KP; i++) {
    result[i*3]   = (rotated[i*3]   + exp_d[i*3])   * scale_s + t_d[0];
    result[i*3+1] = (rotated[i*3+1] + exp_d[i*3+1]) * scale_s + t_d[1];
    result[i*3+2] = (rotated[i*3+2] + exp_d[i*3+2]) * scale_s;  // tz = 0
  }
  return result;
}

// ─── Image helpers ────────────────────────────────────────────────────────────

// Canvas/HTMLImageElement → Float32Array [1, 3, 256, 256], values in [0, 1] RGB
function imageToTensor(img) {
  const SIZE = 256;
  const off = new OffscreenCanvas(SIZE, SIZE);
  const ctx = off.getContext('2d');
  ctx.drawImage(img, 0, 0, SIZE, SIZE);
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);  // RGBA Uint8ClampedArray

  const tensor = new Float32Array(3 * SIZE * SIZE);
  const stride = SIZE * SIZE;
  for (let i = 0; i < SIZE * SIZE; i++) {
    tensor[i]            = data[i*4]   / 255;  // R
    tensor[stride + i]   = data[i*4+1] / 255;  // G
    tensor[stride*2 + i] = data[i*4+2] / 255;  // B
  }
  return tensor;
}

// Float32Array [1, 3, H, W] (values [0,1]) → ImageData [H, W, 4]
function tensorToImageData(data, H, W) {
  const imgData = new ImageData(W, H);
  const stride = H * W;
  for (let i = 0; i < H * W; i++) {
    const di = i * 4;
    imgData.data[di]   = Math.max(0, Math.min(255, data[i]          * 255 + 0.5)) | 0;
    imgData.data[di+1] = Math.max(0, Math.min(255, data[stride+i]   * 255 + 0.5)) | 0;
    imgData.data[di+2] = Math.max(0, Math.min(255, data[stride*2+i] * 255 + 0.5)) | 0;
    imgData.data[di+3] = 255;
  }
  return imgData;
}

// ─── LivePortrait inference ────────────────────────────────────────────────────

async function processSourceImage(imgElement) {
  setStatus('Extracting source features...');
  const pixels = imageToTensor(imgElement);

  // Run F: appearance_feature_extractor  →  feature_3d [1, 32, 16, 64, 64]
  const imgTensor = new ort.Tensor('float32', pixels, [1, 3, 256, 256]);
  const fOut = await sessions.F.run({ source_img: imgTensor });
  console.log('[F] feature_3d dims:', fOut['feature_3d'].dims);
  // Store as Float32Array (not ort Tensor) to avoid cross-session GPU memory issues
  const feature3dData = new Float32Array(fOut['feature_3d'].data);
  const feature3dDims = Array.from(fOut['feature_3d'].dims).map(Number);

  // Run M on source image  →  pitch, yaw, roll, t, exp, scale, kp
  const mOut = await sessions.M.run({ driving_img: imgTensor });
  console.log('[M] outputs:', Object.fromEntries(Object.entries(mOut).map(([k,v]) => [k, Array.from(v.dims)])));
  const pitch = mOut['pitch'].data;   // Float32Array [66]
  const yaw   = mOut['yaw'].data;
  const roll  = mOut['roll'].data;
  const t     = mOut['t'].data;       // [3]
  const exp   = mOut['exp'].data;     // [63]
  const scale = mOut['scale'].data;   // [1]
  const kp    = mOut['kp'].data;      // [63]

  // Compute source x_s = transform_keypoint(source_kp_info)
  const x_s = transformKeypoint(pitch, yaw, roll, t, exp, scale, kp);

  // Store source canonical kp and source rotation for driving composition
  const pitchDeg = headposeToDegree(pitch);
  const yawDeg   = headposeToDegree(yaw);
  const rollDeg  = headposeToDegree(roll);
  const R_s = getRotationMatrix(pitchDeg, yawDeg, rollDeg);

  sourceData = {
    feature3dData,   // Float32Array [1,32,16,64,64]
    feature3dDims,
    x_c_s: new Float32Array(kp),    // [63] canonical keypoints of source
    R_s,             // [9] source rotation
    exp_s: new Float32Array(exp),   // [63]
    scale_s: scale[0],
    t_s: new Float32Array(t),
    x_s,             // [63] transformed source kp
  };

  clearStatus();
  setStatus('Source ready! Start webcam to animate.');
}

async function runFrame(drivingImg) {
  if (!sourceData) return;

  const pixels = imageToTensor(drivingImg);
  const imgTensor = new ort.Tensor('float32', pixels, [1, 3, 256, 256]);

  // M on driving frame
  const mOut = await sessions.M.run({ driving_img: imgTensor });
  const d_pitch = mOut['pitch'].data;
  const d_yaw   = mOut['yaw'].data;
  const d_roll  = mOut['roll'].data;
  const d_t     = mOut['t'].data;
  const d_exp   = mOut['exp'].data;

  // Compose x_d using source canonical kp + driving pose/exp (non-relative)
  const d_pitchDeg = headposeToDegree(d_pitch);
  const d_yawDeg   = headposeToDegree(d_yaw);
  const d_rollDeg  = headposeToDegree(d_roll);
  const R_d = getRotationMatrix(d_pitchDeg, d_yawDeg, d_rollDeg);

  const x_d = composeDrivingKp(
    sourceData.x_c_s,
    R_d,
    d_exp,
    sourceData.scale_s,
    d_t,
  );

  // W: warping_module (reconstruct feature3d tensor each frame to avoid cross-session GPU issues)
  const feat3dTensor = new ort.Tensor('float32', sourceData.feature3dData, sourceData.feature3dDims);
  const kpSrcTensor  = new ort.Tensor('float32', sourceData.x_s, [1, 21, 3]);
  const kpDrvTensor  = new ort.Tensor('float32', x_d,            [1, 21, 3]);
  const wOut = await sessions.W.run({
    feature_3d: feat3dTensor,
    kp_source:  kpSrcTensor,
    kp_driving: kpDrvTensor,
  });

  // G: spade_generator
  const gOut = await sessions.G.run({ warped_feature: wOut['warped_feature'] });
  const outData = gOut['output_img'].data;  // Float32Array [1, 3, 512, 512]

  // Render
  const imgData = tensorToImageData(outData, 512, 512);
  const ctx = $outputCanvas.getContext('2d');
  ctx.putImageData(imgData, 0, 0);
}

// ─── Webcam loop ──────────────────────────────────────────────────────────────

let inferring = false;

async function loop() {
  if (!running) return;
  frameReq = requestAnimationFrame(loop);
  if (inferring || !sourceData) return;
  inferring = true;

  try {
    // Capture raw (un-mirrored) webcam frame for model inference
    // CSS transform:scaleX(-1) on the video element is visual only; pixel data is always un-mirrored
    const wCtx = $webcamCanvas.getContext('2d');
    wCtx.drawImage($webcamPreview, 0, 0, 256, 256);

    await runFrame($webcamCanvas);

    // FPS
    const now = performance.now();
    if (lastFrameTime) {
      const dt = now - lastFrameTime;
      fpsSmooth = fpsSmooth * 0.9 + (1000 / dt) * 0.1;
      $fpsDsp.textContent = `FPS: ${fpsSmooth.toFixed(1)}`;
    }
    lastFrameTime = now;
  } catch (e) {
    console.error('Frame error:', e);
    setStatus('Inference error: ' + e.message);
  } finally {
    inferring = false;
  }
}

// ─── UI Events ────────────────────────────────────────────────────────────────

// Source image drag/drop
$sourceDrop.addEventListener('click', () => $fileInput.click());
$sourceDrop.addEventListener('dragover', e => { e.preventDefault(); $sourceDrop.classList.add('drag-over'); });
$sourceDrop.addEventListener('dragleave', () => $sourceDrop.classList.remove('drag-over'));
$sourceDrop.addEventListener('drop', e => {
  e.preventDefault();
  $sourceDrop.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) loadSourceFile(file);
});
$fileInput.addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) loadSourceFile(file);
});

function loadSourceFile(file) {
  if (!file.type.startsWith('image/')) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    $sourcePreview.src = url;
    $sourcePreview.style.display = 'block';
    $sourceDrop.querySelector('.drop-hint').style.display = 'none';

    if (!sessions.F || !sessions.M) {
      setStatus('Wait for models to finish loading...');
      return;
    }
    await processSourceImage(img);

    // Show output canvas
    $outputCanvas.style.display = 'block';
    $outputPH.style.display = 'none';
  };
  img.src = url;
}

// Webcam button
$webcamBtn.addEventListener('click', async () => {
  if (running) {
    // Stop
    running = false;
    if (frameReq) cancelAnimationFrame(frameReq);
    if (webcamStream) { webcamStream.getTracks().forEach(t => t.stop()); webcamStream = null; }
    $webcamPreview.classList.add('hidden');
    $webcamBtn.textContent = 'Start Webcam';
    $webcamBtn.classList.remove('btn-danger');
    $webcamBtn.classList.add('btn-primary');
    $fpsDsp.textContent = 'FPS: —';
    clearStatus();
    return;
  }

  if (!sourceData) {
    setStatus('Upload a source image first!');
    return;
  }

  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: 'user' } });
    $webcamPreview.srcObject = webcamStream;
    $webcamPreview.classList.remove('hidden');
    await $webcamPreview.play();

    $webcamBtn.textContent = 'Stop';
    $webcamBtn.classList.remove('btn-primary');
    $webcamBtn.classList.add('btn-danger');

    running = true;
    lastFrameTime = 0;
    fpsSmooth = 0;
    clearStatus();
    loop();
  } catch (e) {
    setStatus('Webcam error: ' + e.message);
  }
});

// ─── Boot: load all 4 models ──────────────────────────────────────────────────

(async () => {
  let backend = 'webgpu';
  if (!navigator.gpu) {
    console.warn('WebGPU not available, falling back to WASM');
    backend = 'wasm';
    $backendBadge.textContent = 'WASM';
    $backendBadge.classList.add('wasm');
  }

  try {
    sessions.F = await loadSession('appearance_feature_extractor', 'f-bar', 'f-pct', backend);
    sessions.M = await loadSession('motion_extractor',             'm-bar', 'm-pct', backend);
    sessions.W = await loadSession('warping_module',               'w-bar', 'w-pct', backend);
    sessions.G = await loadSession('spade_generator',              'g-bar', 'g-pct', backend);

    setStatus('Models loaded! Upload a source image to begin.');
    $webcamBtn.disabled = false;

    // If user already dropped an image while models were loading
    if ($sourcePreview.src && $sourcePreview.style.display !== 'none') {
      await processSourceImage($sourcePreview);
    }
  } catch (e) {
    setStatus('Error loading models: ' + e.message);
    console.error(e);
  }
})();
