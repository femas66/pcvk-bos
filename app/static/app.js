const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("captureCanvas");
const captureBtn = document.getElementById("captureBtn");
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const autoScanToggle = document.getElementById("autoScanToggle");
const cameraPicker = document.getElementById("cameraPicker");
const cameraSelect = document.getElementById("cameraSelect");
const cameraStateChip = document.getElementById("cameraStateChip");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const errorBanner = document.getElementById("errorBanner");
const headerModelPill = document.getElementById("headerModelPill");
const contourChip = document.getElementById("contourChip");
const emptyState = document.getElementById("emptyState");
const predictionContent = document.getElementById("predictionContent");
const previewImage = document.getElementById("previewImage");
const predictedClass = document.getElementById("predictedClass");
const predictedConfidence = document.getElementById("predictedConfidence");
const predictedModel = document.getElementById("predictedModel");
const probabilitiesList = document.getElementById("probabilitiesList");
const featureGrid = document.getElementById("featureGrid");
const benchmarkList = document.getElementById("benchmarkList");

let activeStream = null;
let autoScanTimer = null;
let activeController = null;
let isPredicting = false;
let modelReady = false;
let lastPreviewUrl = null;
let modelNotice = "";
let runtimeError = "";

const GUIDE_BOX_RATIO = 0.56;

const FEATURE_LABELS = {
  hue_mean: "Hue Rata-rata",
  saturation_mean: "Saturasi Rata-rata",
  glcm_contrast: "Kontras GLCM",
  glcm_homogeneity: "Homogenitas GLCM",
  aspect_ratio: "Rasio Aspek",
  circularity: "Circularity",
};

function renderErrorBanner() {
  const parts = [modelNotice, runtimeError].filter(Boolean);
  if (!parts.length) {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
    return;
  }
  errorBanner.textContent = parts.join(" ");
  errorBanner.hidden = false;
}

function setModelNotice(message) {
  modelNotice = message;
  renderErrorBanner();
}

function setRuntimeError(message) {
  runtimeError = message;
  renderErrorBanner();
}

function stopAutoScan() {
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
  autoScanToggle.checked = false;
}

function stopCameraStream() {
  if (!activeStream) return;
  for (const track of activeStream.getTracks()) {
    track.stop();
  }
  activeStream = null;
}

async function populateCameras(currentDeviceId) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cameras = devices.filter((d) => d.kind === "videoinput");
  cameraSelect.innerHTML = "";
  if (cameras.length <= 1) {
    cameraPicker.hidden = true;
    return;
  }
  cameras.forEach((cam, idx) => {
    const option = document.createElement("option");
    option.value = cam.deviceId;
    option.textContent = cam.label || `Kamera ${idx + 1}`;
    if (cam.deviceId === currentDeviceId) {
      option.selected = true;
    }
    cameraSelect.appendChild(option);
  });
  cameraPicker.hidden = false;
}

async function startCamera(deviceId) {
  if (!navigator.mediaDevices?.getUserMedia) {
    stopAutoScan();
    cameraStateChip.textContent = "Kamera tidak didukung";
    cameraStateChip.className = "status-chip is-warn";
    cameraPlaceholder.hidden = false;
    captureBtn.disabled = true;
    autoScanToggle.disabled = true;
    setRuntimeError("Browser ini tidak mendukung akses kamera langsung. Gunakan tombol Upload Gambar.");
    return;
  }

  stopCameraStream();
  const videoConstraint = deviceId
    ? { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 960 } }
    : { facingMode: "environment", width: { ideal: 960 }, height: { ideal: 960 } };

  try {
    activeStream = await navigator.mediaDevices.getUserMedia({ video: videoConstraint, audio: false });
    videoEl.srcObject = activeStream;
    cameraPlaceholder.hidden = true;
    cameraStateChip.textContent = "Kamera aktif";
    cameraStateChip.className = "status-chip is-ok";
    autoScanToggle.disabled = !modelReady;
    captureBtn.disabled = !modelReady;
    setRuntimeError("");
    const trackSettings = activeStream.getVideoTracks()[0]?.getSettings();
    await populateCameras(trackSettings?.deviceId);
  } catch (err) {
    stopAutoScan();
    cameraStateChip.textContent = "Kamera nonaktif";
    cameraStateChip.className = "status-chip is-warn";
    cameraPlaceholder.hidden = false;
    captureBtn.disabled = true;
    autoScanToggle.disabled = true;
    setRuntimeError(`Akses kamera gagal (${err.name || "izin ditolak"}). Gunakan tombol Upload Gambar.`);
  }
}

function renderBenchmarks(metrics) {
  benchmarkList.innerHTML = "";
  if (!metrics || !metrics.models) {
    const p = document.createElement("p");
    p.className = "muted-note";
    p.textContent = "Belum ada data evaluasi model.";
    benchmarkList.appendChild(p);
    return;
  }

  const entries = Object.entries(metrics.models).sort((a, b) => b[1].f1_macro - a[1].f1_macro);
  for (const [name, scores] of entries) {
    const row = document.createElement("div");
    row.className = name === metrics.best_model ? "benchmark-row is-best" : "benchmark-row";

    const label = document.createElement("span");
    label.textContent = name === metrics.best_model ? `${name} (Aktif)` : name;

    const val = document.createElement("span");
    const aucText = scores.roc_auc != null ? ` · AUC ${(scores.roc_auc * 100).toFixed(1)}%` : "";
    val.textContent = `Akurasi ${(scores.accuracy * 100).toFixed(1)}% · F1 ${(scores.f1_macro * 100).toFixed(1)}%${aucText}`;

    row.append(label, val);
    benchmarkList.appendChild(row);
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    modelReady = Boolean(data.model_loaded);

    if (modelReady) {
      const acc = data.metrics?.accuracy != null ? ` (${(data.metrics.accuracy * 100).toFixed(1)}%)` : "";
      headerModelPill.textContent = `Model: ${data.best_model_name}${acc}`;
      setModelNotice("");
      captureBtn.disabled = !activeStream;
      autoScanToggle.disabled = !activeStream;
    } else {
      headerModelPill.textContent = "Model belum dilatih";
      captureBtn.disabled = true;
      autoScanToggle.disabled = true;
      setModelNotice("Model klasifikasi belum tersedia. Jalankan pelatihan dataset terlebih dahulu.");
    }
    renderBenchmarks(data.metrics);
  } catch {
    headerModelPill.textContent = "Server tidak terhubung";
    setModelNotice("Gagal menghubungi server backend.");
  }
}

function updatePreview(blob) {
  if (lastPreviewUrl) {
    URL.revokeObjectURL(lastPreviewUrl);
  }
  lastPreviewUrl = URL.createObjectURL(blob);
  previewImage.src = lastPreviewUrl;
  previewImage.hidden = false;
}

function renderPrediction(data) {
  emptyState.hidden = true;
  predictionContent.hidden = false;

  predictedClass.textContent = data.predicted_class;
  predictedConfidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
  predictedModel.textContent = data.model_name || "-";

  contourChip.hidden = false;
  if (data.contour_detected) {
    contourChip.textContent = "Kontur biji terdeteksi";
    contourChip.className = "status-chip is-ok";
  } else {
    contourChip.textContent = "Kontur kurang jelas (latar polos disarankan)";
    contourChip.className = "status-chip is-warn";
  }

  probabilitiesList.innerHTML = "";
  const sortedProbs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
  for (const [clsName, prob] of sortedProbs) {
    const row = document.createElement("div");
    row.className = "prob-row";

    const header = document.createElement("div");
    header.className = "prob-header";
    const nameSpan = document.createElement("span");
    nameSpan.textContent = clsName;
    const pctSpan = document.createElement("span");
    pctSpan.textContent = `${(prob * 100).toFixed(1)}%`;
    header.append(nameSpan, pctSpan);

    const progress = document.createElement("progress");
    progress.max = 1;
    progress.value = prob;
    progress.setAttribute("aria-label", `Probabilitas ${clsName}`);

    row.append(header, progress);
    probabilitiesList.appendChild(row);
  }

  featureGrid.innerHTML = "";
  for (const [key, label] of Object.entries(FEATURE_LABELS)) {
    const box = document.createElement("div");
    box.className = "feature-item";
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    const val = data.feature_summary?.[key];
    dd.textContent = val != null ? String(val) : "-";
    box.append(dt, dd);
    featureGrid.appendChild(box);
  }
}

async function classifyBlob(blob, filename = "frame.jpg", { interrupt = false } = {}) {
  if (!modelReady) {
    setModelNotice("Model klasifikasi belum tersedia. Jalankan pelatihan dataset terlebih dahulu.");
    return;
  }
  if (isPredicting) {
    if (!interrupt || !activeController) return;
    activeController.abort();
  }

  const controller = new AbortController();
  activeController = controller;
  isPredicting = true;
  captureBtn.disabled = true;

  try {
    const formData = new FormData();
    formData.append("file", blob, filename);

    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const data = await res.json();
    if (!res.ok) {
      setRuntimeError(data.detail || "Gagal mengklasifikasikan gambar.");
      return;
    }
    updatePreview(blob);
    setRuntimeError("");
    renderPrediction(data);
  } catch (err) {
    if (err.name === "AbortError") return;
    setRuntimeError("Terjadi kesalahan koneksi saat mengirim gambar ke server.");
  } finally {
    if (activeController === controller) {
      activeController = null;
      isPredicting = false;
      captureBtn.disabled = !activeStream || !modelReady;
    }
  }
}

function captureAndPredict() {
  if (!activeStream || videoEl.readyState < 2 || isPredicting) return;
  const vw = videoEl.videoWidth;
  const vh = videoEl.videoHeight;
  if (!vw || !vh) return;

  const stageSide = Math.min(vw, vh);
  const cropSide = Math.max(1, Math.round(stageSide * GUIDE_BOX_RATIO));
  const sx = Math.floor((vw - cropSide) / 2);
  const sy = Math.floor((vh - cropSide) / 2);

  const ctx = canvasEl.getContext("2d");
  ctx.drawImage(videoEl, sx, sy, cropSide, cropSide, 0, 0, canvasEl.width, canvasEl.height);
  canvasEl.toBlob((blob) => {
    if (blob) {
      classifyBlob(blob, "camera.jpg");
    }
  }, "image/jpeg", 0.92);
}

captureBtn.addEventListener("click", captureAndPredict);
uploadBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) {
    stopAutoScan();
    classifyBlob(file, file.name, { interrupt: true });
    fileInput.value = "";
  }
});

autoScanToggle.addEventListener("change", () => {
  if (autoScanTimer) {
    clearInterval(autoScanTimer);
    autoScanTimer = null;
  }
  if (autoScanToggle.checked) {
    captureAndPredict();
    autoScanTimer = setInterval(captureAndPredict, 1500);
  }
});

cameraSelect.addEventListener("change", () => {
  startCamera(cameraSelect.value);
});

window.addEventListener("beforeunload", stopCameraStream);

async function init() {
  await loadHealth();
  await startCamera();
}

init();
