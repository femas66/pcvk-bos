const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("captureCanvas");
const captureBtn = document.getElementById("captureBtn");
const uploadBtn = document.getElementById("uploadBtn");
const fileInput = document.getElementById("fileInput");
const autoScanToggle = document.getElementById("autoScanToggle");
const cameraPicker = document.getElementById("cameraPicker");
const cameraSelect = document.getElementById("cameraSelect");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const startCameraBtn = document.getElementById("startCameraBtn");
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
const datasetTotal = document.getElementById("datasetTotal");
const datasetNotice = document.getElementById("datasetNotice");
const datasetChart = document.getElementById("datasetChart");
const datasetRows = document.getElementById("datasetRows");
const formatCount = new Intl.NumberFormat("id-ID");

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
  R_mean: "R Mean",
  R_std: "R Std",
  R_skew: "R Skewness",
  G_mean: "G Mean",
  G_std: "G Std",
  G_skew: "G Skewness",
  B_mean: "B Mean",
  B_std: "B Std",
  B_skew: "B Skewness",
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
    autoScanToggle.disabled = !modelReady;
    captureBtn.disabled = !modelReady;
    setRuntimeError("");
    const trackSettings = activeStream.getVideoTracks()[0]?.getSettings();
    await populateCameras(trackSettings?.deviceId);
  } catch (err) {
    stopAutoScan();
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

  const entries = Object.entries(metrics.models);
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

function renderDataset(metrics) {
  const counts = Object.entries(metrics?.class_counts ?? {})
    .filter(([, count]) => Number.isInteger(count) && count >= 0);
  const total = metrics?.sample_count;

  if (Number.isInteger(total) && total >= 0) {
    datasetTotal.textContent = formatCount.format(total);
  }
  if (!counts.length) {
    datasetNotice.textContent = "Rincian jumlah gambar per jenis kopi belum tersedia.";
    return;
  }

  const scale = Math.max(1, Math.ceil(Math.max(...counts.map(([, count]) => count)) / 100) * 100);
  for (const [name, count] of counts) {
    const row = datasetRows.insertRow();
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = name;
    row.append(label);

    const cell = row.insertCell();
    const value = document.createElement("span");
    value.textContent = formatCount.format(count);
    const bar = document.createElement("span");
    bar.className = "dataset-bar";
    bar.style.setProperty("--bar-width", `${count / scale * 100}%`);
    bar.setAttribute("aria-hidden", "true");
    cell.append(value, bar);
  }
  datasetChart.hidden = false;
  datasetNotice.hidden = true;
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error("Gagal memuat status server.");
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
    renderDataset(data.metrics);
  } catch {
    headerModelPill.textContent = "Server tidak terhubung";
    setModelNotice("Gagal menghubungi server backend.");
    datasetNotice.textContent = "Dataset gagal dimuat. Muat ulang halaman untuk mencoba lagi.";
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

startCameraBtn.addEventListener("click", async () => {
  startCameraBtn.disabled = true;
  try {
    await startCamera();
  } finally {
    startCameraBtn.disabled = false;
  }
});

window.addEventListener("beforeunload", stopCameraStream);

async function init() {
  await loadHealth();
}

init();
