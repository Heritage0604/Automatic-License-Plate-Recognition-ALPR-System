// ============================================================
// Plate Watch dashboard logic
// ============================================================

const $ = (sel) => document.querySelector(sel);

const vehicleConfInput = $("#vehicleConf");
const plateConfInput = $("#plateConf");
const ocrConfInput = $("#ocrConf");
const vehicleConfVal = $("#vehicleConfVal");
const plateConfVal = $("#plateConfVal");
const ocrConfVal = $("#ocrConfVal");

function getThresholds() {
  return {
    vehicle_conf: parseFloat(vehicleConfInput.value),
    plate_conf: parseFloat(plateConfInput.value),
    ocr_conf: parseFloat(ocrConfInput.value),
  };
}

[
  [vehicleConfInput, vehicleConfVal],
  [plateConfInput, plateConfVal],
  [ocrConfInput, ocrConfVal],
].forEach(([input, label]) => {
  input.addEventListener("input", () => {
    label.textContent = parseFloat(input.value).toFixed(2);
  });
});

// ---------------------------------------------------------
// Upload
// ---------------------------------------------------------

const dropzone = $("#dropzone");
const fileInput = $("#fileInput");
const uploadBtn = $("#uploadDetectBtn");
let selectedFile = null;

// dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.style.borderColor = "var(--accent)";
});
dropzone.addEventListener("dragleave", () => {
  dropzone.style.borderColor = "var(--line)";
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.style.borderColor = "var(--line)";
  if (e.dataTransfer.files.length) {
    selectedFile = e.dataTransfer.files[0];
    fileInput.files = e.dataTransfer.files;
    onFileChosen();
  }
});
fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  onFileChosen();
});

function onFileChosen() {
  uploadBtn.disabled = !selectedFile;
  if (selectedFile) {
    dropzone.querySelector("span:last-child").textContent = selectedFile.name;
  }
}

uploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  uploadBtn.disabled = true;
  uploadBtn.textContent = "Detecting…";

  const form = new FormData();
  form.append("image", selectedFile);
  const t = getThresholds();
  form.append("vehicle_conf", t.vehicle_conf);
  form.append("plate_conf", t.plate_conf);
  form.append("ocr_conf", t.ocr_conf);

  try {
    const res = await fetch("/api/detect", { method: "POST", body: form });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderResult(data);
    refreshDashboard();
  } catch (err) {
    alert("Detection failed: " + err.message);
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Run detection";
  }
});

// ---------------------------------------------------------
// Live camera
// ---------------------------------------------------------

const video = $("#video");
const canvas = $("#canvas");
const camStartBtn = $("#camStartBtn");
const camStopBtn = $("#camStopBtn");
const camCaptureBtn = $("#camCaptureBtn");
const liveToggle = $("#liveToggle");

let mediaStream = null;
let liveTimer = null;

camStartBtn.addEventListener("click", async () => {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment" },
    });
    video.srcObject = mediaStream;
    camStartBtn.disabled = true;
    camStopBtn.disabled = false;
    camCaptureBtn.disabled = false;
    liveToggle.disabled = false;
  } catch (err) {
    alert("Could not access camera: " + err.message);
  }
});

camStopBtn.addEventListener("click", stopCamera);

function stopCamera() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  video.srcObject = null;
  camStartBtn.disabled = false;
  camStopBtn.disabled = true;
  camCaptureBtn.disabled = true;
  liveToggle.disabled = true;
  liveToggle.checked = false;
  stopLiveLoop();
}

function grabFrameDataUrl() {
  const w = video.videoWidth || 640;
  const h = video.videoHeight || 480;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0, w, h);
  return canvas.toDataURL("image/jpeg", 0.85);
}

async function detectFrame(save) {
  const t = getThresholds();
  const payload = { image: grabFrameDataUrl(), save, ...t };
  const res = await fetch("/api/detect_frame", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return res.json();
}

camCaptureBtn.addEventListener("click", async () => {
  camCaptureBtn.disabled = true;
  camCaptureBtn.textContent = "Detecting…";
  try {
    const data = await detectFrame(true);
    if (data.error) throw new Error(data.error);
    renderResult(data);
    refreshDashboard();
  } catch (err) {
    alert("Live detection failed: " + err.message);
  } finally {
    camCaptureBtn.disabled = false;
    camCaptureBtn.textContent = "Capture & save";
  }
});

liveToggle.addEventListener("change", () => {
  if (liveToggle.checked) startLiveLoop();
  else stopLiveLoop();
});

function startLiveLoop() {
  stopLiveLoop();
  liveTimer = setInterval(async () => {
    try {
      const data = await detectFrame(false);
      if (!data.error) renderResult(data, { silent: true });
    } catch (_) {
      /* skip frame errors silently */
    }
  }, 1800);
}

function stopLiveLoop() {
  if (liveTimer) clearInterval(liveTimer);
  liveTimer = null;
}

// ---------------------------------------------------------
// Render detection result
// ---------------------------------------------------------

const annotatedImage = $("#annotatedImage");
const resultPlaceholder = $("#resultPlaceholder");
const vehicleList = $("#vehicleList");

function renderResult(data, opts = {}) {
  if (data.annotated_image) {
    annotatedImage.src = "data:image/jpeg;base64," + data.annotated_image;
    resultPlaceholder.style.display = "none";
  }

  vehicleList.innerHTML = "";

  if (!data.vehicles || data.vehicles.length === 0) {
    vehicleList.innerHTML = `<p class="placeholder">No vehicles detected at the current thresholds.</p>`;
    return;
  }

  data.vehicles.forEach((v, idx) => {
    const card = document.createElement("div");
    card.className = "vehicle-card";

    let platesHtml = "";
    if (!v.plates || v.plates.length === 0) {
      platesHtml = `<div class="no-plate">No plate detected on this vehicle.</div>`;
    } else {
      platesHtml = v.plates
        .map(
          (p) => `
        <div class="plate-row">
          <img src="data:image/jpeg;base64,${p.plate_thumb}" alt="plate crop" />
          <div>
            <div class="plate-text">${p.ocr_text ? p.ocr_text : "(unreadable)"}</div>
            <div class="plate-meta">plate ${(p.plate_conf * 100).toFixed(0)}% · ocr ${(p.ocr_conf * 100).toFixed(0)}%</div>
          </div>
        </div>
      `,
        )
        .join("");
    }

    card.innerHTML = `
      <h3><span>Vehicle ${idx + 1} — ${v.label}</span><span class="conf">${(v.confidence * 100).toFixed(0)}%</span></h3>
      ${platesHtml}
    `;
    vehicleList.appendChild(card);
  });
}

// ---------------------------------------------------------
// Stats + recent detections
// ---------------------------------------------------------

async function loadStats() {
  try {
    const res = await fetch("/api/stats");
    const s = await res.json();
    $("#statCarsToday").textContent = s.cars_today;
    $("#statPlatesToday").textContent = s.plates_today;
    $("#statAvgOcr").textContent = (s.avg_ocr_conf * 100).toFixed(0) + "%";
    $("#statTotal").textContent = s.total_detections;
  } catch (_) {
    /* stats are non-critical */
  }
}

async function loadRecent() {
  const recentList = $("#recentList");
  try {
    const res = await fetch("/api/records/recent?limit=5");
    const rows = await res.json();
    if (!rows.length) {
      recentList.innerHTML = `<p class="placeholder">No detections yet.</p>`;
      return;
    }
    recentList.innerHTML = rows
      .map(
        (r) => `
      <div class="recent-row">
        ${r.thumbnail ? `<img src="data:image/jpeg;base64,${r.thumbnail}" />` : ""}
        <span class="recent-text">${r.ocr_text || r.vehicle_label || "no read"}</span>
        <span class="recent-meta">${(r.timestamp || "").replace("T", " ")} · ${r.source}</span>
      </div>
    `,
      )
      .join("");
  } catch (_) {
    recentList.innerHTML = `<p class="placeholder">Could not load recent detections.</p>`;
  }
}

function refreshDashboard() {
  loadRecords();
  loadStats();
  loadRecent();
}

// ---------------------------------------------------------
// Records table (view / edit / delete)
// ---------------------------------------------------------

const recordsBody = $("#recordsBody");
$("#refreshBtn").addEventListener("click", refreshDashboard);

async function loadRecords() {
  const res = await fetch("/api/records");
  const rows = await res.json();
  recordsBody.innerHTML = "";

  if (!rows.length) {
    recordsBody.innerHTML = `<tr class="empty-row"><td colspan="10">No detections saved yet.</td></tr>`;
    return;
  }

  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.dataset.id = r.id;
    tr.innerHTML = `
      <td>${r.id}</td>
      <td>${(r.timestamp || "").replace("T", " ")}</td>
      <td>${r.source}</td>
      <td><input class="editable" data-field="vehicle_label" value="${r.vehicle_label ?? ""}" /></td>
      <td><input class="editable" data-field="vehicle_conf" type="number" step="0.01" value="${r.vehicle_conf ?? 0}" style="width:60px" /></td>
      <td><input class="editable" data-field="plate_conf" type="number" step="0.01" value="${r.plate_conf ?? 0}" style="width:60px" /></td>
      <td><input class="editable" data-field="ocr_text" value="${r.ocr_text ?? ""}" /></td>
      <td><input class="editable" data-field="ocr_conf" type="number" step="0.01" value="${r.ocr_conf ?? 0}" style="width:60px" /></td>
      <td class="thumb-cell">${r.thumbnail ? `<img src="data:image/jpeg;base64,${r.thumbnail}" />` : "—"}</td>
      <td class="row-actions">
        <button class="btn btn--ghost save-btn">Save</button>
        <button class="btn btn--danger del-btn">Delete</button>
      </td>
    `;
    recordsBody.appendChild(tr);
  });

  recordsBody.querySelectorAll(".save-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      const tr = e.target.closest("tr");
      const id = tr.dataset.id;
      const fields = {};
      tr.querySelectorAll(".editable").forEach((input) => {
        const field = input.dataset.field;
        fields[field] =
          input.type === "number" ? parseFloat(input.value) : input.value;
      });
      const res = await fetch(`/api/records/${id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(fields),
      });
      const data = await res.json();
      if (data.error) alert("Update failed: " + data.error);
      else {
        btn.textContent = "Saved ✓";
        setTimeout(() => (btn.textContent = "Save"), 1200);
      }
    });
  });

  recordsBody.querySelectorAll(".del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      const tr = e.target.closest("tr");
      const id = tr.dataset.id;
      if (!confirm(`Delete record #${id}?`)) return;
      const res = await fetch(`/api/records/${id}`, { method: "DELETE" });
      const data = await res.json();
      if (data.error) alert("Delete failed: " + data.error);
      else tr.remove();
    });
  });
}

// initial load
refreshDashboard();
