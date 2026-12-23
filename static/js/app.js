/* CatCam front-end logic. */

const $ = (id) => document.getElementById(id);

// ---- tabs ----------------------------------------------------------------

const tabs = document.querySelectorAll(".tab");
const panes = {
  live: $("pane-live"),
  detections: $("pane-detections"),
  settings: $("pane-settings"),
};

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    Object.values(panes).forEach((p) => p.classList.add("hidden"));
    panes[tab.dataset.tab].classList.remove("hidden");
    if (tab.dataset.tab === "detections") loadDetections();
    if (tab.dataset.tab === "settings") loadSettings();
  });
});

// ---- live status -----------------------------------------------------------

function setStateBadge(el, state) {
  el.textContent = state.toUpperCase();
  el.className = "state-badge value " + state;
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();

    // Cat presence badge
    const presence = $("presence");
    if (s.cat_present) {
      presence.textContent = "CAT!";
      presence.className = "badge badge-cat value";
    } else {
      presence.textContent = "CLEAR";
      presence.className = "badge badge-idle value";
    }
    $("cat-overlay").classList.toggle("hidden", !s.cat_present);
    $("cat-count").textContent = s.cat_count ?? 0;

    // Jetson telemetry (tegrastats) — shown only when available
    const t = s.telemetry || {};
    document.querySelectorAll("[data-telemetry]").forEach((el) => {
      el.classList.toggle("hidden", !t.available);
    });
    if (t.available) {
      $("power-w").textContent =
        t.power_mw != null ? `${(t.power_mw / 1000).toFixed(1)} W` : "-- W";
      $("gpu-util").textContent = t.gpu_util != null ? `${t.gpu_util} %` : "-- %";
      $("cpu-util").textContent = t.cpu_util != null ? `${t.cpu_util} %` : "-- %";
      $("cpu-temp").textContent =
        t.cpu_temp_c != null ? `${t.cpu_temp_c.toFixed(1)} °C` : "-- °C";
      $("gpu-temp").textContent =
        t.gpu_temp_c != null ? `${t.gpu_temp_c.toFixed(1)} °C` : "-- °C";
    }

    // Recording / cooldown state
    setStateBadge($("recording-state"), s.recording_state || "monitoring");
    $("recording-overlay").classList.toggle(
      "hidden",
      s.recording_state !== "saving"
    );

    $("confidence").textContent = (s.confidence ?? 0).toFixed(2);
    $("fps").textContent = (s.fps ?? 0).toFixed(1);
    $("inference-ms").textContent = `${Math.round(s.inference_ms ?? 0)} ms`;

    // Camera link
    const cam = $("camera-state");
    if (s.camera_connected) {
      cam.textContent = `LIVE ${Number(s.camera_fps ?? 0).toFixed(0)}fps`;
      cam.className = "state-badge monitoring value";
    } else {
      cam.textContent = "RECONNECTING";
      cam.className = "state-badge saving value";
    }
    $("camera-offline").classList.toggle("hidden", !!s.camera_connected);

    // Model loading banner
    $("model-banner").classList.toggle("hidden", !!s.model_loaded);

    // Hold-off banner
    $("holdoff-banner").classList.toggle("hidden", !s.holdoff_active);
    $("holdoff-count").textContent = Math.ceil(s.holdoff_remaining ?? 0);

    if (s.version) $("app-version").textContent = "v" + s.version;
  } catch (err) {
    console.error("status poll failed", err);
  }
}

setInterval(pollStatus, 2000);
pollStatus();

// ---- detections --------------------------------------------------------------

function fmtDuration(sec) {
  if (!sec && sec !== 0) return "";
  return `${Math.round(sec)}s`;
}

function detectionCard(ev) {
  const card = document.createElement("div");
  card.className = "detection-card";

  if (ev.image) {
    const img = document.createElement("img");
    img.src = ev.image;
    img.loading = "lazy";
    img.alt = `Cat detection at ${ev.time}`;
    card.appendChild(img);
  }

  const meta = document.createElement("div");
  meta.className = "meta";

  const when = document.createElement("span");
  when.className = "when";
  when.textContent = ev.time.replace("T", " ");
  meta.appendChild(when);

  const conf = document.createElement("span");
  conf.className = "conf";
  conf.textContent = `${(ev.labels || []).join(", ") || "cat"} · ${(ev.confidence * 100).toFixed(0)}%`;
  meta.appendChild(conf);

  if (ev.clip) {
    const pill = document.createElement("span");
    pill.className = "clip-pill";
    pill.textContent = `🎬 clip ${fmtDuration(ev.clip_duration)}`;
    meta.appendChild(pill);
  }

  card.appendChild(meta);
  card.addEventListener("click", () => openLightbox(ev));
  return card;
}

async function loadDetections() {
  try {
    const res = await fetch("/api/detections?limit=200");
    const data = await res.json();
    $("detection-total").textContent = data.total ?? (data.detections || []).length;

    const grid = $("detection-grid");
    grid.innerHTML = "";
    if (!data.detections || data.detections.length === 0) {
      const note = document.createElement("p");
      note.className = "muted empty-note";
      note.textContent = "No cats caught on camera yet.";
      grid.appendChild(note);
      return;
    }
    data.detections.forEach((ev) => grid.appendChild(detectionCard(ev)));
  } catch (err) {
    console.error("failed to load detections", err);
  }
}

$("detection-refresh").addEventListener("click", loadDetections);

// ---- lightbox ------------------------------------------------------------------

function openLightbox(ev) {
  $("lightbox-img").src = ev.image || "";
  const clip = $("lightbox-clip");
  if (ev.clip) {
    clip.href = ev.clip;
    clip.classList.remove("hidden");
  } else {
    clip.classList.add("hidden");
  }
  $("lightbox-caption").textContent =
    `${ev.time.replace("T", " ")} · ${(ev.confidence * 100).toFixed(0)}% confidence` +
    (ev.clip_duration ? ` · clip ${fmtDuration(ev.clip_duration)}` : "");
  $("lightbox").classList.remove("hidden");
}

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lightbox-img").src = "";
}

$("lightbox-close").addEventListener("click", closeLightbox);
$("lightbox").addEventListener("click", (e) => {
  if (e.target === $("lightbox")) closeLightbox();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
});

// ---- settings ----------------------------------------------------------------------

async function loadSettings() {
  try {
    const res = await fetch("/api/settings");
    const s = await res.json();

    $("set-confidence").value = s.detection_confidence;
    $("set-recording").value = s.recording_length;
    $("set-holdoff").value = s.holdoff;
    $("set-live-fps").value = s.live_fps;
    $("set-quality").value = s.jpeg_quality;
    $("quality-value").textContent = s.jpeg_quality;

    $("set-tracking-enabled").checked = s.tracking_enabled !== false;
    $("set-tracking-confirm-hits").value = s.tracking_confirm_hits ?? 3;
    $("set-tracking-confirm-window").value = s.tracking_confirm_window ?? 5;
    $("set-tracking-tentative-age").value = s.tracking_tentative_age_sec ?? 0.5;
    $("set-tracking-coast").value = s.tracking_coast_sec ?? 2;
    $("set-tracking-damping").value = s.tracking_damping_tau_sec ?? 1;
    $("set-tracking-gate").value = s.tracking_gate_mahalanobis_sq ?? 9.21;
    $("set-tracking-gate-iou").value = s.tracking_gate_iou_min ?? 0.1;

    const select = $("set-resolution");
    select.innerHTML = "";
    (s.live_resolutions || []).forEach((r) => {
      const opt = document.createElement("option");
      opt.value = `${r.width}x${r.height}`;
      opt.textContent = `${r.width} × ${r.height}`;
      select.appendChild(opt);
    });
    select.value = `${s.live_width}x${s.live_height}`;
    if (select.selectedIndex < 0 && select.options.length) select.selectedIndex = 0;
  } catch (err) {
    console.error("failed to load settings", err);
  }
}

$("set-quality").addEventListener("input", (e) => {
  $("quality-value").textContent = e.target.value;
});

$("save-settings").addEventListener("click", async () => {
  const [w, h] = ($("set-resolution").value || "960x540").split("x").map(Number);
  const payload = {
    detection_confidence: parseFloat($("set-confidence").value),
    recording_length: parseFloat($("set-recording").value),
    holdoff: parseFloat($("set-holdoff").value),
    live_width: w,
    live_height: h,
    live_fps: parseInt($("set-live-fps").value, 10),
    jpeg_quality: parseInt($("set-quality").value, 10),
    tracking_enabled: $("set-tracking-enabled").checked,
    tracking_confirm_hits: parseInt($("set-tracking-confirm-hits").value, 10),
    tracking_confirm_window: parseInt($("set-tracking-confirm-window").value, 10),
    tracking_tentative_age_sec: parseFloat($("set-tracking-tentative-age").value),
    tracking_coast_sec: parseFloat($("set-tracking-coast").value),
    tracking_damping_tau_sec: parseFloat($("set-tracking-damping").value),
    tracking_gate_mahalanobis_sq: parseFloat($("set-tracking-gate").value),
    tracking_gate_iou_min: parseFloat($("set-tracking-gate-iou").value),
  };
  const msg = $("save-msg");
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    msg.textContent = "Saved ✓";
    msg.style.color = "var(--green)";
  } catch (err) {
    msg.textContent = `Save failed: ${err.message}`;
    msg.style.color = "var(--red)";
  }
  setTimeout(() => (msg.textContent = ""), 4000);
});