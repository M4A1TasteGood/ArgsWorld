import { PointView, rotateVector } from "./assets/point-view.js";
import { cameraHint, lookRotation, orbitCamera, translateCamera } from "./assets/camera-nav.js";
import { rgbVideo } from "./assets/rgb-video.js";
import { sceneOrientation } from "./assets/scene-orientation.js";
import { TrajectoryRecorder } from "./assets/trajectory.js";

const element = (id) => document.getElementById(id);
const viewport = element("viewport");
let canvas = element("point-view");
const capture = element("capture");
const preview = element("rgb-preview");
const filmstrip = element("filmstrip");
const renderButton = element("render-button");
const interpolationToggle = element("interpolation-toggle");
const fileInput = element("file-input");
const chooseImageButton = element("choose-image");
const imageSummary = element("file-name");
const promptInput = element("prompt");
const promptError = element("prompt-error");
const activity = element("activity");
const errorBanner = element("error");
const sceneDownload = element("scene-download");
const contextCount = element("context-count");
const sceneForm = element("scene-form");
const fovInput = element("fov-input");
const axesToggle = element("toggle-axes");
const axesPanel = element("axes-panel");
const axisInputs = ["axis-x", "axis-y", "axis-z"].map(element);
const trajectoryToggle = element("trajectory-toggle");
const trajectoryStatus = element("trajectory-status");
const maxUploadBytes = 64 * 1024 * 1024;
const sourceForms = {
  image: {
    label: "Image",
    title: "Start with an image",
    intro: "Upload a photo and describe the scene to generate its first 3D view.",
  },
  text: {
    label: "Text",
    title: "Start with text",
    intro: "Describe a scene to generate its first image and 3D view.",
  },
};

const defaultCamera = { position: [0, 0, 0], quaternion: [1, 0, 0, 0], fov: 55 };
const directions = {
  KeyW: [0, 0, -1],
  KeyA: [-1, 0, 0],
  KeyS: [0, 0, 1],
  KeyD: [1, 0, 0],
  KeyQ: [0, -1, 0],
  KeyE: [0, 1, 0],
};

let frames = [];
let frameGuides = [];
let sessionId = null;
let camera = { ...defaultCamera };
let selected = -1;
let hovered = -1;
let previewSelected = false;
let pending = null;
let unappliedRender = null;
let sceneView = null;
let outputMode = "points";
let sceneUrl = null;
let sceneDepth = 1;
let guideScale = 1;
let focus = cameraHint(defaultCamera, null, 1);
let aspect = 4 / 3;
let drawRequest = 0;
let source = null;
let selectedImage = null;
let sessionSource = null;
let normalizationMode = "auto";
let showGuides = true;
let orientationCenter = defaultCamera.position;
let axisAngles = [0, 0, 0];
let orientation = sceneOrientation(axisAngles, orientationCenter);
let trajectoryMode = false;
let renderedTrajectory = null;
const trajectory = new TrajectoryRecorder();

function setAxesOpen(open) {
  axesPanel.hidden = !open;
  axesToggle.setAttribute("aria-expanded", String(open));
}

function applyAxes() {
  const angles = axisInputs.map((input) => input.valueAsNumber);
  if (!angles.every(Number.isFinite)) return;
  axisAngles = angles;
  orientation = sceneOrientation(axisAngles, orientationCenter);
  updatedPose();
}

function cameraFor(frame) {
  return { ...frame.camera, fov: frame.camera.fov ?? frame.fov ?? defaultCamera.fov };
}

function framePreview() {
  const frame = previewSelected ? frames[selected] : null;
  const url = frame?.rgb ?? pending?.image;
  if (url && preview.getAttribute("src") !== url) {
    preview.src = url;
  }
  preview.hidden = !url;
}

function setError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = !message;
}

function setPromptError(message) {
  promptError.textContent = message;
  promptError.hidden = !message;
  if (message) {
    promptInput.setAttribute("aria-invalid", "true");
    promptInput.focus();
  } else {
    promptInput.removeAttribute("aria-invalid");
  }
}

function readPrompt() {
  const value = promptInput.value.trim();
  if (!value) {
    setPromptError("Enter a description of the scene.");
    return null;
  }
  if ([...value].length > 512) {
    setPromptError("Use a prompt with 512 characters or fewer.");
    return null;
  }
  setPromptError("");
  return value;
}

function updateFov() {
  const degrees = Math.round(camera.fov);
  fovInput.value = degrees;
  element("fov-info").textContent = `${degrees}°`;
}

function updateStatus() {
  const active = Boolean(frames.length || pending);
  const initializing = pending?.kind === "initial";
  const rendering = pending?.kind === "render";
  viewport.dataset.active = String(active);
  viewport.setAttribute("aria-busy", String(initializing));
  element("import-panel").hidden = active;
  element("frame-dock").hidden = !active;
  element("viewport-info").hidden = !active;
  sceneDownload.hidden = !sceneUrl || Boolean(pending);
  capture.hidden = !active;
  element("capture-progress").hidden = !initializing;
  const startingMessage = {
    image: "Generating first 3D view",
    text: "Generating image and 3D scene",
  };
  if (initializing) element("capture-message").textContent = startingMessage[source];
  const busy = Boolean(pending) || !frames.length;
  const cameraLocked = !frames.length || trajectory.recording;
  const renderSettingsLocked = cameraLocked || Boolean(pending || unappliedRender);
  renderButton.disabled = busy || (trajectoryMode && !unappliedRender && (trajectory.recording || !trajectory.latest));
  interpolationToggle.disabled = renderSettingsLocked || trajectoryMode;
  element("interpolation-option").hidden = trajectoryMode;
  fovInput.disabled = cameraLocked;
  element("reset-camera").disabled = cameraLocked;
  axesToggle.disabled = cameraLocked;
  if (cameraLocked) setAxesOpen(false);
  trajectoryToggle.disabled = renderSettingsLocked;
  trajectoryToggle.setAttribute("aria-pressed", String(trajectoryMode));
  trajectoryStatus.hidden = !trajectoryMode || rendering;
  trajectoryStatus.dataset.recording = String(trajectory.recording);
  const pathFrameCount = (trajectory.cameras?.length ?? 1) - 1;
  const pathFrames = pathFrameCount === 1 ? "1 frame" : `${pathFrameCount} frames`;
  const pathStatus = trajectory.recording ? "Recording… release Space to finish"
    : (trajectory.latest ? `${pathFrames} · Ctrl+Z to undo` : "Hold Space and move");
  trajectoryStatus.textContent = pathStatus;
  element("toggle-guides").disabled = !frames.length;
  const renderLabel = trajectoryMode ? "Render path" : "Render view";
  renderButton.title = `${renderLabel} (Shift+Enter)`;
  element("render-label").textContent = rendering ? "Rendering…" : renderLabel;
  element("frame-count").textContent = frames.length === 1 ? "1 view" : `${frames.length} views`;
  element("frame-resolution").textContent = frames.length ? `${frames[0].width} × ${frames[0].height}` : "";
  const normalizationInfo = element("normalization-info");
  normalizationInfo.hidden = !active;
  normalizationInfo.textContent = `Normalization ${normalizationMode === "off" ? "Off" : "Auto"}`;
  const activeSource = sessionSource ?? (initializing ? source : null);
  element("session-name").textContent = activeSource ? `${sourceForms[activeSource].label} scene` : "New scene";
  activity.hidden = !active || rendering;
  updateFov();
  if (initializing) {
    activity.dataset.state = "working";
    activity.textContent = "Creating scene…";
  } else if (active && !rendering) {
    activity.dataset.state = "ready";
    activity.textContent = "Ready";
  } else {
    delete activity.dataset.state;
    activity.textContent = "";
  }
  framePreview();
  layoutCapture();
}

function updateSelection() {
  for (const button of filmstrip.querySelectorAll("[data-frame]")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.frame) === selected));
  }
  framePreview();
  scheduleDraw();
}

function selectFrame(index) {
  if (!frames[index] || trajectory.recording) return;
  if (pending?.kind === "render") pending.browsed = true;
  selected = index;
  hovered = -1;
  previewSelected = true;
  camera = orientation.toPreviewCamera(cameraFor(frames[index]));
  updateFov();
  updateSelection();
}

function rebuildFilmstrip() {
  const previousScroll = filmstrip.scrollLeft;
  const nodes = frames.map((frame, index) => {
    const button = document.createElement("button");
    button.className = "thumb";
    button.type = "button";
    button.dataset.frame = index;
    button.setAttribute("aria-label", `Go to view ${index + 1}`);
    button.setAttribute("aria-pressed", String(index === selected));
    const image = new Image();
    image.alt = "";
    image.src = frame.rgb;
    image.draggable = false;
    const number = document.createElement("span");
    number.className = "position-number";
    number.textContent = index + 1;
    button.append(image, number);
    button.addEventListener("click", () => selectFrame(index));
    button.addEventListener("pointerenter", (event) => {
      if (event.pointerType === "mouse") {
        hovered = index;
        scheduleDraw();
      }
    });
    button.addEventListener("pointerleave", () => {
      if (hovered === index) {
        hovered = -1;
        scheduleDraw();
      }
    });
    return button;
  });
  if (pending) {
    const tile = document.createElement("div");
    tile.className = "thumb pending";
    tile.setAttribute("role", "status");
    if (pending.image) {
      const image = new Image();
      image.alt = "";
      image.src = pending.image;
      tile.append(image);
    }
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "pending-label";
    label.textContent = pending.kind === "initial" ? "Creating scene…"
      : (trajectoryMode ? "Rendering path…" : "Rendering view…");
    tile.append(spinner, label);
    nodes.push(tile);
  }
  filmstrip.replaceChildren(...nodes);
  filmstrip.scrollLeft = previousScroll;
}

function scrollToLatest() {
  filmstrip.scrollLeft = filmstrip.scrollWidth;
}

function layoutCapture() {
  if (capture.hidden) return;
  const bounds = viewport.getBoundingClientRect();
  viewport.style.setProperty("--capture-ratio", aspect);
  capture.style.width = `${Math.min(bounds.width * 0.85, bounds.height * 0.7 * aspect)}px`;
  scheduleDraw();
}

new ResizeObserver(layoutCapture).observe(viewport);

function scheduleDraw() {
  if (!sceneView || drawRequest) return;
  drawRequest = requestAnimationFrame(() => {
    drawRequest = 0;
    const captureHeight = capture.getBoundingClientRect().height;
    if (!captureHeight) return;
    const canvasHeight = viewport.getBoundingClientRect().height;
    const verticalAngle = camera.fov * Math.PI / 360;
    const viewportFov = 360 / Math.PI * Math.atan(Math.tan(verticalAngle) * canvasHeight / captureHeight);
    try {
      sceneView.draw(orientation.toSceneCamera(camera), viewportFov, {
        guides: showGuides ? frameGuides : [],
        trajectory: trajectoryMode ? trajectory.active ?? trajectory.latest ?? renderedTrajectory?.path : null,
        trajectoryCameras: trajectoryMode ? trajectory.cameras ?? renderedTrajectory?.cameras : null,
        highlighted: hovered,
        aspect,
        sceneDepth,
        guideScale,
      });
    } catch (error) {
      setError(error.message);
    }
  });
}

function estimateDepth(data, origin) {
  const view = new DataView(data);
  const count = data.byteLength / 16;
  const distances = [];
  const stride = Math.max(1, Math.ceil(count / 600));
  for (let index = 0; index < count; index += stride) {
    const offset = 16 * index;
    const distance = Math.hypot(...origin.map((value, axis) => view.getFloat32(offset + axis * 4, true) - value));
    if (Number.isFinite(distance) && distance > 0) distances.push(distance);
  }
  distances.sort((left, right) => left - right);
  return distances[Math.floor(distances.length / 2)] ?? 1;
}

async function synchronizeClouds(nextFrames) {
  const endpointClouds = new Map();
  for (const frame of nextFrames) {
    if (!frame.cloud) throw new Error("The render did not return all depth point clouds.");
    endpointClouds.set(frame.cloud, frame);
  }
  const missing = [...endpointClouds].filter(([url]) => !sceneView.hasCloud(url));
  const transfers = missing.map(async ([url, frame]) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error("Could not load a depth point cloud.");
    const data = await response.arrayBuffer();
    if (data.byteLength !== frame.pointCount * 16) {
      throw new Error("The depth point cloud returned an unexpected size.");
    }
    return [url, data];
  });
  const uploads = new Map(await Promise.all(transfers));
  const latest = nextFrames.at(-1);
  const latestData = uploads.get(latest.cloud);
  const measuredDepth = latestData?.byteLength ? estimateDepth(latestData, latest.camera.position) : null;
  sceneView.updateClouds(endpointClouds.keys(), uploads);
  return measuredDepth;
}

async function synchronizeScene(result, output) {
  const firstScene = !sceneView;
  try {
    if (firstScene) {
      const Viewer = output === "spz" ? (await import("./assets/spz-view.js")).SpzView : PointView;
      sceneView = new Viewer(canvas, scheduleDraw);
      canvas.hidden = false;
    }
    return await (output === "spz" ? sceneView.updateScene(result.scene) : synchronizeClouds(result.frames));
  } catch (error) {
    if (firstScene) {
      sceneView?.destroy();
      sceneView = null;
      const replacement = canvas.cloneNode();
      replacement.hidden = true;
      canvas.replaceWith(replacement);
      canvas = replacement;
    }
    throw error;
  }
}

async function requestFrames(url, options) {
  const response = await fetch(url, { method: "POST", ...options });
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const message = result?.error;
    throw new Error(typeof message === "string" ? message : `The request failed (HTTP ${response.status}).`);
  }
  if (!result?.sessionId || !Array.isArray(result.frames) || !result.frames.length) {
    throw new Error("The server did not return a frame.");
  }
  return result;
}

async function applyResult(result, requestedOutput) {
  const responseOutput = result.output ?? "points";
  if (responseOutput !== requestedOutput) {
    throw new Error("The server returned a different scene output format.");
  }
  if (responseOutput === "spz" && (typeof result.scene !== "string" || !result.scene)) {
    throw new Error("The server did not return an SPZ scene.");
  }

  const latest = result.frames.at(-1);
  const nextCamera = cameraFor(latest);
  const nextAspect = latest.width / latest.height;
  const measuredDepth = await synchronizeScene(result, responseOutput);
  const preferredDepth = responseOutput === "spz"
    ? [result.sceneDepth, measuredDepth]
    : [measuredDepth, result.sceneDepth];

  sessionId = result.sessionId;
  normalizationMode = result.normalization ?? normalizationMode;
  outputMode = responseOutput;
  sceneUrl = outputMode === "spz" ? result.scene : null;
  if (sceneUrl) {
    sceneDownload.href = sceneUrl;
    canvas.setAttribute("aria-label", "Accumulated 3D Gaussian scene");
  }
  sceneDepth = preferredDepth.find((depth) => Number.isFinite(depth) && depth > 0) ?? sceneDepth;
  focus = cameraHint(nextCamera, result.cameraHint, sceneDepth);
  if (!frames.length) {
    guideScale = sceneDepth;
    orientationCenter = focus.orbitCenter;
    orientation = sceneOrientation(axisAngles, orientationCenter);
  }
  frames = result.frames;
  frameGuides = frames.map((frame) => ({
    ...cameraFor(frame), rgb: frame.rgb, width: frame.width, height: frame.height,
  }));
  if (!pending?.browsed) {
    selected = frames.length - 1;
    hovered = -1;
    previewSelected = false;
    camera = orientation.toPreviewCamera(nextCamera);
  }
  aspect = nextAspect;
  const { contextFrames, contextLimit } = result;
  const hasContext = Number.isInteger(contextFrames) && Number.isInteger(contextLimit)
    && contextLimit > 0 && contextFrames >= 0 && contextFrames <= contextLimit;
  contextCount.hidden = !hasContext;
  if (hasContext) {
    contextCount.textContent = `${contextFrames} of ${contextLimit}`;
    contextCount.setAttribute("aria-label", `${contextFrames} of ${contextLimit} model context frames`);
  }
  rgbVideo.update(result.video);
  framePreview();
}

function openSceneForm(nextSource, focus = true) {
  if (pending || frames.length) return;
  const form = sourceForms[nextSource];
  source = nextSource;
  element("form-title").textContent = form.title;
  element("form-intro").textContent = form.intro;
  element("image-field").hidden = source === "text";
  element("start-options").hidden = true;
  element("import-panel").setAttribute("aria-labelledby", "form-title");
  sceneForm.hidden = false;
  setError("");
  setPromptError("");
  if (focus) (source === "text" ? promptInput : chooseImageButton).focus();
}

function chooseImage(file) {
  if (!file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setError("Choose an image file.");
    return;
  }
  if (file.size >= maxUploadBytes) {
    setError("Choose an image under 64 MiB.");
    return;
  }
  selectedImage = file;
  imageSummary.textContent = file.name;
  setError("");
}

async function createScene(event) {
  event.preventDefault();
  if (!source || pending || frames.length) return;
  const prompt = readPrompt();
  if (!prompt) return;
  const image = source === "image" ? selectedImage : null;
  if (source === "image" && !image) {
    setError("Choose an image before creating the scene.");
    chooseImageButton.focus();
    return;
  }
  setError("");
  const output = document.querySelector('input[name="output"]:checked').value;
  normalizationMode = element("normalization").value;
  const objectUrl = image ? URL.createObjectURL(image) : null;
  pending = { kind: "initial", image: objectUrl };
  updateStatus();
  rebuildFilmstrip();

  try {
    const body = new FormData();
    body.append("source", source);
    if (image) body.append("image", image);
    body.append("output", output);
    body.append("prompt", prompt);
    body.append("normalization", normalizationMode);
    await applyResult(await requestFrames("/api/session", { body }), output);
    sessionSource = source;
  } catch (error) {
    setError(error.message);
  } finally {
    pending = null;
    updateStatus();
    rebuildFilmstrip();
    if (frames.length) scrollToLatest();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
}

function nextView() {
  const matches = (pose) => frames.some((frame) => {
    const earlier = orientation.toPreviewCamera(cameraFor(frame));
    const distance = Math.hypot(...pose.position.map((value, axis) => value - earlier.position[axis]));
    const rotationDot = pose.quaternion.reduce((dot, value, axis) => dot + value * earlier.quaternion[axis], 0);
    return distance < 0.0001 && Math.abs(rotationDot) > 0.999999 && pose.fov === earlier.fov;
  });
  if (!matches(camera)) return { camera, orbit: false };

  const center = orientation.toPreviewPosition(focus.orbitCenter);
  for (let step = 1; step <= frames.length; step += 1) {
    const pose = orbitCamera(camera, center, step);
    if (!matches(pose)) return { camera: pose, orbit: orientation.keepsOrbitPlane };
  }
  return { camera: translateCamera(camera, focus, directions.KeyS, 1), orbit: false };
}

async function renderFrame() {
  if (!sessionId || pending || renderButton.disabled) return;
  const previousPreview = previewSelected;
  hovered = -1;
  previewSelected = false;
  pending = { kind: "render" };
  setError("");
  updateStatus();
  rebuildFilmstrip();
  scrollToLatest();

  try {
    if (!unappliedRender) {
      const frameCount = frames.length;
      let payload = { frameCount, trajectory: trajectory.latest };
      if (!trajectoryMode) {
        const interpolate = interpolationToggle.checked;
        const view = interpolate ? nextView() : { camera, orbit: false };
        payload = { frameCount, interpolate, orbit: view.orbit, camera: orientation.toSceneCamera(view.camera) };
      }
      unappliedRender = await requestFrames(`/api/session/${encodeURIComponent(sessionId)}/render`, {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }
    await applyResult(unappliedRender, outputMode);
    unappliedRender = null;
    if (trajectoryMode) {
      renderedTrajectory = { path: trajectory.latest, cameras: trajectory.cameras };
      trajectory.clear();
    }
  } catch (error) {
    if (!pending.browsed) previewSelected = previousPreview;
    setError(error.message);
  } finally {
    const browsed = pending.browsed;
    pending = null;
    updateStatus();
    rebuildFilmstrip();
    if (!browsed) scrollToLatest();
  }
}

promptInput.addEventListener("input", () => {
  if (!promptError.hidden) setPromptError("");
});
for (const button of document.querySelectorAll("[data-source]")) {
  button.addEventListener("click", () => openSceneForm(button.dataset.source));
}
element("back-to-start").addEventListener("click", () => {
  sceneForm.hidden = true;
  element("start-options").hidden = false;
  element("import-panel").setAttribute("aria-labelledby", "start-title");
  setError("");
  document.querySelector(`[data-source="${source}"]`).focus();
});
sceneForm.addEventListener("submit", createScene);
chooseImageButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  chooseImage(fileInput.files[0]);
  fileInput.value = "";
});
window.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
viewport.addEventListener("dragover", (event) => {
  if (frames.length || pending || !event.dataTransfer.types.includes("Files")) return;
  event.dataTransfer.dropEffect = "copy";
  viewport.dataset.drop = "true";
});
viewport.addEventListener("dragleave", (event) => {
  if (!viewport.contains(event.relatedTarget)) delete viewport.dataset.drop;
});
viewport.addEventListener("drop", (event) => {
  delete viewport.dataset.drop;
  if (frames.length || pending || !event.dataTransfer.files.length) return;
  if (event.dataTransfer.files.length !== 1) {
    setError("Drop one image to create a scene.");
    return;
  }
  if (source !== "image" || sceneForm.hidden) openSceneForm("image", false);
  chooseImage(event.dataTransfer.files[0]);
  if (errorBanner.hidden) promptInput.focus();
});
renderButton.addEventListener("click", renderFrame);
element("reset-camera").addEventListener("click", () => selectFrame(0));
axesToggle.addEventListener("click", () => setAxesOpen(axesPanel.hidden));
const axesControl = element("scene-axes");
document.addEventListener("pointerdown", (event) => {
  if (!axesPanel.hidden && !axesControl.contains(event.target)) setAxesOpen(false);
});
axesControl.addEventListener("keydown", (event) => {
  if (event.code !== "Escape" || axesPanel.hidden) return;
  setAxesOpen(false);
  axesToggle.focus();
});
for (const [index, input] of axisInputs.entries()) {
  input.addEventListener("input", applyAxes);
  input.addEventListener("change", () => {
    if (!Number.isFinite(input.valueAsNumber)) input.value = axisAngles[index];
    applyAxes();
  });
}
for (const button of axesPanel.querySelectorAll("[data-axis-preset]")) {
  button.addEventListener("click", () => {
    axisInputs[0].value = button.dataset.axisPreset;
    axisInputs[1].value = 0;
    axisInputs[2].value = 0;
    applyAxes();
  });
}
trajectoryToggle.addEventListener("click", () => {
  trajectoryMode = !trajectoryMode;
  updateStatus();
  if (trajectoryMode) viewport.focus({ preventScroll: true });
});
element("toggle-guides").addEventListener("click", (event) => {
  showGuides = !showGuides;
  event.currentTarget.setAttribute("aria-pressed", String(showGuides));
  scheduleDraw();
});
fovInput.addEventListener("input", () => {
  camera = { ...camera, fov: fovInput.valueAsNumber };
  updatedPose();
});
for (const button of document.querySelectorAll("[data-open-guide]")) {
  button.addEventListener("click", () => element("guide-dialog").showModal());
}
element("open-formats").addEventListener("click", () => element("formats-dialog").showModal());

const fullscreen = element("fullscreen-button");
if (document.fullscreenEnabled) {
  fullscreen.hidden = false;
  fullscreen.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement === viewport) await document.exitFullscreen();
      else await viewport.requestFullscreen();
    } catch (error) {
      setError(error.message);
    }
  });
  document.addEventListener("fullscreenchange", () => {
    const active = document.fullscreenElement === viewport;
    fullscreen.textContent = active ? "Exit full screen" : "Full screen";
    fullscreen.setAttribute("aria-pressed", String(active));
  });
}

function updatedPose() {
  if (pending?.kind === "render") pending.browsed = true;
  if (trajectory.recording) trajectory.record(orientation.toSceneCamera(camera));
  selected = -1;
  hovered = -1;
  previewSelected = false;
  updateFov();
  updateSelection();
}

function move(direction, steps) {
  if (!frames.length) return;
  camera = translateCamera(camera, focus, direction, steps);
  updatedPose();
}

function look(horizontal, vertical) {
  if (!frames.length || (!horizontal && !vertical)) return;
  const [forwardX, forwardY, forwardZ] = rotateVector(camera.quaternion, [0, 0, -1]);
  const yaw = Math.atan2(-forwardX, -forwardZ) - 0.004 * horizontal;
  const pitch = Math.max(-1.45, Math.min(1.45, Math.asin(Math.max(-1, Math.min(1, forwardY))) - 0.004 * vertical));
  camera = { ...camera, quaternion: lookRotation(yaw, pitch) };
  updatedPose();
}

const keysDown = new Map();
let moveRequest = 0;
let previousTick = 0;

function moveHeldKeys(now) {
  moveRequest = 0;
  if (!keysDown.size) return;
  const elapsed = Math.min(0.06, (now - previousTick) / 1000);
  previousTick = now;
  const direction = [0, 0, 0];
  for (const [key, start] of keysDown) {
    if (now - start < 160) continue;
    directions[key].forEach((value, axis) => { direction[axis] += value; });
  }
  const length = Math.hypot(...direction);
  if (length) move(direction.map((value) => value / length), 6 * elapsed);
  moveRequest = requestAnimationFrame(moveHeldKeys);
}

window.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.altKey) return;
  const target = event.target instanceof Element ? event.target : null;
  if (target?.closest("input, textarea, select, dialog, [contenteditable], #rgb-video-panel")) return;
  if (event.ctrlKey || event.metaKey) {
    if (trajectoryMode && !pending && !unappliedRender && !event.shiftKey && event.code === "KeyZ"
        && (trajectory.recording || trajectory.latest)) {
      event.preventDefault();
      if (event.repeat) return;
      if (trajectory.recording) trajectory.cancel();
      else trajectory.undo();
      updateStatus();
    }
    return;
  }
  if (trajectoryMode && event.code === "Space" && frames.length && !pending && !unappliedRender
      && !target?.closest("button, a")) {
    event.preventDefault();
    if (!event.repeat && trajectory.begin(orientation.toSceneCamera(camera))) {
      updatedPose();
      updateStatus();
    }
    return;
  }
  if (event.shiftKey && event.code === "Enter" && frames.length) {
    event.preventDefault();
    if (!event.repeat) renderFrame();
    return;
  }
  if (!(event.code in directions) || !frames.length) return;
  event.preventDefault();
  if (keysDown.has(event.code)) return;
  const now = performance.now();
  keysDown.set(event.code, now);
  move(directions[event.code], 1);
  if (!moveRequest) {
    previousTick = now;
    moveRequest = requestAnimationFrame(moveHeldKeys);
  }
});
window.addEventListener("keyup", (event) => {
  keysDown.delete(event.code);
  if (event.code === "Space" && trajectory.recording) {
    event.preventDefault();
    trajectory.finish(orientation.toSceneCamera(camera));
    updateStatus();
  }
});
window.addEventListener("blur", () => {
  keysDown.clear();
  if (trajectory.recording) {
    trajectory.cancel();
    updateStatus();
  }
});

let mouse = null;
const touches = new Map();
const location = (event) => [event.clientX, event.clientY];

function touchCenter() {
  const [a, b] = touches.values();
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

viewport.addEventListener("contextmenu", (event) => {
  if (frames.length) event.preventDefault();
});
viewport.addEventListener("wheel", (event) => {
  if (!frames.length || event.ctrlKey || (event.target instanceof Element && event.target.closest(".viewport-bar"))) return;
  event.preventDefault();
  const pixels = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1;
  look(-event.deltaX * pixels, -event.deltaY * pixels);
}, { passive: false });
viewport.addEventListener("pointerdown", (event) => {
  if (!frames.length || (event.target instanceof Element && event.target.closest(".viewport-bar"))) return;
  if (event.pointerType === "touch") {
    touches.set(event.pointerId, location(event));
  } else if (event.button === 2) {
    mouse = { id: event.pointerId, coordinates: location(event) };
  } else {
    return;
  }
  viewport.setPointerCapture(event.pointerId);
  if (mouse || touches.size > 1) viewport.dataset.looking = "true";
});
viewport.addEventListener("pointermove", (event) => {
  if (touches.has(event.pointerId)) {
    const previous = touches.size > 1 ? touchCenter() : null;
    touches.set(event.pointerId, location(event));
    if (previous) {
      const current = touchCenter();
      look(current[0] - previous[0], current[1] - previous[1]);
    }
  } else if (mouse?.id === event.pointerId) {
    const current = location(event);
    look(current[0] - mouse.coordinates[0], current[1] - mouse.coordinates[1]);
    mouse.coordinates = current;
  }
});

function finishPointer(event) {
  touches.delete(event.pointerId);
  if (mouse?.id === event.pointerId) mouse = null;
  if (!mouse && touches.size < 2) delete viewport.dataset.looking;
}

viewport.addEventListener("pointerup", finishPointer);
viewport.addEventListener("pointercancel", finishPointer);
viewport.addEventListener("lostpointercapture", finishPointer);
