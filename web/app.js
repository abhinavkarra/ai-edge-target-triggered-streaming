const $ = id => document.getElementById(id);
let state = {running:false, preview:false};
let busy = false;
let lastError = "";
let eventSignature = "";
let selectedVideo = "";

function notice(message) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}

async function api(path, options = {}) {
  const response = await fetch(path, {cache:"no-store", ...options});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function updateControls() {
  const locked = busy || state.running;
  const targetMode = $("mode").value === "target";
  const videoSource = $("source").value === "video";
  const worldModel = $("model").value === "yolov8s-world.pt";
  $("target-section").hidden = !targetMode;
  $("mode-help").textContent = targetMode
    ? "Matches only the person in the reference photo; this is not a headcount. Choose Detect all people to find everyone."
    : "Detects visible people without identity matching. Use this for general people detection.";
  $("video-source").hidden = !videoSource;
  $("video-analysis").hidden = !videoSource;
  $("world-settings").hidden = !worldModel;
  $("camera-source").hidden = videoSource;
  for (const id of ["mode","target","file","upload-button","events-enabled","source",
    "video","video-file","upload-video-button","every-frame","camera","model","world-classes",
    "experiment","condition","s3-upload"]) $(id).disabled = locked;
  $("delete-target").disabled = locked || !$("target").value || $("target").value === "default";
  $("delete-video").disabled = locked || !$("video").value;
  $("clear-events").disabled = state.running;
  $("start").disabled = locked || (targetMode && !$("target").value) ||
    (videoSource && !$("video").value);
  $("stop").disabled = busy || !state.running;
  document.querySelector(".upload").style.opacity = locked ? ".5" : "1";
  document.querySelector(".upload").style.pointerEvents = locked ? "none" : "auto";
  $("run-status").classList.toggle("active", state.running);
  $("run-status").lastElementChild.textContent = state.running
    ? (state.preview ? "Running" : "Starting") : "Stopped";
  $("live-badge").textContent = state.preview ? "LIVE" : state.running ? "STARTING" : "OFFLINE";
  $("live-badge").classList.toggle("live", state.preview);
  $("preview").hidden = !state.preview;
  $("empty-preview").hidden = state.preview;
  $("empty-preview").querySelector("strong").textContent = state.running ? "Starting video" : "Video is stopped";
  $("empty-preview").querySelector("p").textContent = state.running
    ? "Loading the detector and opening the selected source." : "Start detection to see the annotated preview.";
}

function showReference() {
  const id = $("target").value;
  $("reference-image").hidden = !id;
  $("ref-placeholder").hidden = !!id;
  if (id) $("reference-image").src = "/api/target-image/" + id;
  updateControls();
}

async function loadTargets(selected) {
  const targets = await api("/api/targets");
  const previous = selected || $("target").value;
  $("target").replaceChildren();
  for (const target of targets) {
    const option = document.createElement("option");
    option.value = target.id;
    option.textContent = target.name;
    $("target").append(option);
  }
  if (targets.some(t => t.id === previous)) $("target").value = previous;
  $("delete-target").disabled = state.running || !$("target").value || $("target").value === "default";
  showReference();
}

async function loadVideos(selected) {
  const videos = await api("/api/videos");
  const previous = selected || $("video").value || selectedVideo;
  $("video").replaceChildren();
  for (const item of videos) {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.name;
    $("video").append(option);
  }
  if (videos.some(item => item.id === previous)) $("video").value = previous;
  selectedVideo = $("video").value;
  $("delete-video").disabled = state.running || !selectedVideo;
  updateControls();
}

async function loadEvents() {
  const query = new URLSearchParams({
    start:$("event-start").value, end:$("event-end").value,
    label:$("event-category").value
  });
  const events = await api("/api/events?" + query);
  const categories = $("event-category");
  const knownCategories = new Set([...categories.options].map(option => option.value));
  for (const label of events.map(event => event.label)) {
    if (knownCategories.has(label)) continue;
    const option = document.createElement("option");
    option.value = label;
    option.textContent = label;
    categories.append(option);
    knownCategories.add(label);
  }
  const signature = query.toString() + JSON.stringify(events.map(e => e.id));
  if (signature === eventSignature) return;
  eventSignature = signature;
  const list = $("events");
  list.replaceChildren();
  $("event-count").textContent = events.length + (events.length === 1 ? " event" : " events");
  if (!events.length) {
    const empty = document.createElement("p");
    empty.className = "event-empty";
    empty.textContent = "No events yet. Start detection to collect events.";
    list.append(empty);
  }
  for (const event of events) {
    const card = document.createElement("div");
    card.className = "event";
    const image = document.createElement("img");
    image.src = "/api/event-image/" + event.id;
    image.alt = event.label;
    const text = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = event.label;
    const detail = document.createElement("small");
    detail.textContent = new Date(event.timestamp).toLocaleString() +
      " · score " + Number(event.confidence).toFixed(2);
    text.append(title, detail);
    const remove = document.createElement("button");
    remove.className = "danger event-delete";
    remove.textContent = "Delete";
    remove.disabled = state.running;
    remove.addEventListener("click", async () => {
      try {
        await api("/api/events/" + event.id, {method:"DELETE"});
        eventSignature = "";
        await loadEvents();
      } catch (error) { notice(error.message); }
    });
    card.append(image, text, remove);
    list.append(card);
  }
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B","KB","MB","GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return (bytes / (1024 ** index)).toFixed(index ? 1 : 0) + " " + units[index];
}

function drawRunChart(id, history, valueFor, color, formatter) {
  const canvas = $(id);
  const width = canvas.clientWidth || 320;
  const height = 180;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const context = canvas.getContext("2d");
  context.scale(scale, scale);
  context.clearRect(0, 0, width, height);
  const runs = history.slice(-8);
  if (!runs.length) return;
  const values = runs.map(valueFor);
  const max = Math.max(...values, 1);
  const gap = 8;
  const barWidth = Math.max(12, (width - gap * (runs.length + 1)) / runs.length);
  context.font = "11px system-ui";
  runs.forEach((run, index) => {
    const x = gap + index * (barWidth + gap);
    const barHeight = Math.max(2, (height - 46) * values[index] / max);
    context.fillStyle = color;
    context.fillRect(x, height - 31 - barHeight, barWidth, barHeight);
    context.fillStyle = "#91a3b8";
    context.textAlign = "center";
    context.fillText("#" + (index + 1), x + barWidth / 2, height - 12);
    context.fillText(formatter(values[index]), x + barWidth / 2, height - 35 - barHeight);
  });
}

async function loadMetrics() {
  const [metrics, history] = await Promise.all([
    api("/api/metrics"), api("/api/metrics/history")
  ]);
  const cards = [
    ["Captured frames", metrics.captured_frames || 0],
    ["Inference FPS", metrics.inference_fps || 0],
    ["Inference latency", (metrics.mean_inference_ms || 0) + " ms avg · " +
      (metrics.p95_inference_ms || 0) + " ms p95"],
    ["Process CPU", (metrics.mean_cpu_percent || 0) + "%"],
    ["S3 JPEG payload bytes transferred", formatBytes(metrics.s3_payload_bytes || 0)],
    ["Raw input bytes", formatBytes(metrics.raw_frame_bytes || 0)],
    ["Simulated cloud bytes", formatBytes(metrics.simulated_cloud_bytes || 0)],
    ["Estimated bytes saved", formatBytes(metrics.estimated_bytes_saved || 0) +
      " · " + (metrics.estimated_savings_percent || 0) + "%"]
  ];
  const container = $("metrics-cards");
  container.replaceChildren();
  for (const [label, value] of cards) {
    const card = document.createElement("div");
    card.className = "metric-card";
    const title = document.createElement("small");
    title.textContent = label;
    const output = document.createElement("strong");
    output.textContent = value;
    card.append(title, output);
    container.append(card);
  }
  $("metrics-note").textContent = metrics.bandwidth_note ||
    "No benchmark run yet. Metrics are local estimates; this demo does not send footage over a network.";
  const recentRuns = history.slice(-8);
  const labels = $("run-labels");
  labels.replaceChildren();
  recentRuns.forEach((run, index) => {
    const item = document.createElement("span");
    item.textContent = "#" + (index + 1) + " " + run.experiment + " · " +
      run.condition + " · " + (run.model || "model unspecified") + " · " +
      (run.inference_fps || 0) + " FPS";
    labels.append(item);
  });
  drawRunChart("fps-chart", history, run => run.inference_fps || 0, "#42d5bd",
    value => value.toFixed(1));
  drawRunChart("bandwidth-chart", history, run => run.estimated_bytes_saved || 0, "#72c9da",
    formatBytes);
}

async function refresh() {
  try {
    state = await api("/api/state");
    updateControls();
    if (state.preview) $("preview").src = "/api/preview?t=" + Date.now();
    if (state.error && state.error !== lastError) {
      lastError = state.error;
      notice("Detector stopped. " + state.error);
    }
    await Promise.all([loadEvents(), loadMetrics()]);
  } catch (error) {
    notice("Console connection failed. " + error.message);
  }
}

$("target").addEventListener("change", showReference);
$("mode").addEventListener("change", updateControls);
$("model").addEventListener("change", updateControls);
$("source").addEventListener("change", updateControls);
$("video").addEventListener("change", () => {
  selectedVideo = $("video").value;
  updateControls();
});
$("event-start").addEventListener("change", () => { eventSignature = ""; loadEvents(); });
$("event-end").addEventListener("change", () => { eventSignature = ""; loadEvents(); });
$("event-category").addEventListener("change", () => { eventSignature = ""; loadEvents(); });
$("delete-target").addEventListener("click", async () => {
  const id = $("target").value;
  if (!id || id === "default" || !confirm("Delete this uploaded reference photo?")) return;
  try {
    await api("/api/targets/" + id, {method:"DELETE"});
    await loadTargets();
  } catch (error) { notice(error.message); }
});
$("delete-video").addEventListener("click", async () => {
  const id = $("video").value;
  if (!id || !confirm("Delete this uploaded video clip?")) return;
  try {
    await api("/api/videos/" + id, {method:"DELETE"});
    await loadVideos();
  } catch (error) { notice(error.message); }
});
$("clear-events").addEventListener("click", async () => {
  if (!confirm("Delete all stored event photos and records?")) return;
  try {
    await api("/api/events", {method:"DELETE"});
    eventSignature = "";
    await loadEvents();
  } catch (error) { notice(error.message); }
});
$("upload-video-button").addEventListener("click", () => $("video-file").click());
$("video-file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  if (file.size > 512 * 1024 * 1024) {
    notice("Video must be 512 MB or smaller.");
    event.target.value = "";
    return;
  }
  busy = true; updateControls(); notice("");
  try {
    const uploaded = await api("/api/videos?name=" + encodeURIComponent(file.name), {
      method:"POST", body:file
    });
    await loadVideos(uploaded.id);
    notice("Video uploaded. Select it and start detection.");
  } catch (error) {
    notice(error.message);
  } finally {
    event.target.value = "";
    busy = false; updateControls();
  }
});
$("upload-button").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", async event => {
  const files = [...event.target.files];
  if (!files.length) return;
  busy = true; updateControls(); notice("");
  let selected;
  try {
    for (const file of files) {
      if (file.size > 8 * 1024 * 1024) throw new Error("Each photo must be 8 MB or smaller.");
      const result = await api("/api/targets?name=" + encodeURIComponent(file.name), {
        method:"POST", body:file
      });
      selected = result.id;
    }
    notice("Reference photo uploaded.");
  } catch (error) {
    notice(error.message);
  } finally {
    await loadTargets(selected).catch(error => notice(error.message));
    event.target.value = "";
    busy = false; updateControls();
  }
});

$("start").addEventListener("click", async () => {
  busy = true; updateControls(); notice(""); lastError = "";
  try {
    await api("/api/start", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({mode:$("mode").value, target:$("target").value, source:$("source").value,
        video_id:$("video").value, camera:Number($("camera").value),
        every_frame:$("source").value === "video" && $("every-frame").checked,
        events:$("events-enabled").checked, model:$("model").value,
        s3_upload:$("mode").value === "target" && $("s3-upload").checked,
        classes:$("world-classes").value,
        experiment:$("experiment").value,
        condition:$("condition").value})});
    await refresh();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

$("stop").addEventListener("click", async () => {
  busy = true; updateControls();
  try {
    await api("/api/stop", {method:"POST"});
    $("preview").removeAttribute("src");
    notice("");
    await refresh();
  } catch (error) { notice(error.message); }
  finally { busy = false; updateControls(); }
});

loadTargets().then(loadVideos).then(refresh).catch(error => notice(error.message));
setInterval(refresh, 1500);
