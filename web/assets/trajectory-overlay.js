import { centeredCornerRays, worldFrustumCorners } from "./camera-guide-geometry.js";

const PATH_COLOR = "#c5b4ff";
const OUTLINE = "#171329";
const MARKER_COLORS = ["#78efcd", "#f1ecff", "#ffd074"];
const INNER_CAMERA_DEPTH = 0.055;
const END_CAMERA_DEPTH = 0.085;

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function atDepth(start, end, depth) {
  const fraction = (depth - start[2]) / (end[2] - start[2]);
  return [
    start[0] + (end[0] - start[0]) * fraction,
    start[1] + (end[1] - start[1]) * fraction,
    depth,
  ];
}

function projector(camera, viewportFov, width, height, sceneDepth, rotateVector) {
  const right = rotateVector(camera.quaternion, [1, 0, 0]);
  const up = rotateVector(camera.quaternion, [0, 1, 0]);
  const forward = rotateVector(camera.quaternion, [0, 0, -1]);
  const focal = height / (2 * Math.tan(viewportFov * Math.PI / 360));
  const near = Math.max(0.0001, sceneDepth * 0.006);

  function view(position) {
    const offset = position.map((value, axis) => value - camera.position[axis]);
    return [dot(right, offset), dot(up, offset), dot(forward, offset)];
  }

  function pixel([x, y, depth]) {
    return [width / 2 + x * focal / depth, height / 2 - y * focal / depth];
  }

  function segment(path, start, end) {
    if (start[2] < near && end[2] < near) return;
    const from = start[2] < near ? atDepth(start, end, near) : start;
    const to = end[2] < near ? atDepth(end, start, near) : end;
    path.moveTo(...pixel(from));
    path.lineTo(...pixel(to));
  }

  return { view, segment };
}

function addFrustum(path, projection, camera, aspect, depth) {
  const origin = projection.view(camera.position);
  const rays = centeredCornerRays(camera.fov ?? 55, aspect);
  const corners = worldFrustumCorners(camera, rays, depth).map(projection.view);
  for (let index = 0; index < corners.length; index += 1) {
    projection.segment(path, origin, corners[index]);
    projection.segment(path, corners[index], corners[(index + 1) % corners.length]);
  }
}

function outlined(context, path, color, width) {
  context.lineWidth = width + 3;
  context.strokeStyle = OUTLINE;
  context.stroke(path);
  context.lineWidth = width;
  context.strokeStyle = color;
  context.stroke(path);
}

export class TrajectoryOverlay {
  constructor(viewCanvas, rotateVector) {
    this.rotateVector = rotateVector;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "trajectory-overlay";
    this.canvas.hidden = true;
    this.canvas.setAttribute("aria-hidden", "true");
    this.canvas.style.pointerEvents = "none";
    viewCanvas.after(this.canvas);
    this.context = this.canvas.getContext("2d");
  }

  draw(camera, viewportFov, { trajectory, trajectoryCameras, aspect, sceneDepth, guideScale = 1 }, bounds) {
    const { canvas, context } = this;
    const visible = context && bounds.width > 0 && bounds.height > 0 &&
      (trajectory?.length > 1 || trajectoryCameras?.length > 0);
    canvas.hidden = !visible;
    if (!visible) return;

    const { width, height } = bounds;
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const pixelWidth = Math.round(width * scale);
    const pixelHeight = Math.round(height * scale);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
    }
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, width, height);
    context.lineCap = "round";
    context.lineJoin = "round";

    const projection = projector(camera, viewportFov, width, height, sceneDepth, this.rotateVector);
    if (trajectory?.length > 1) {
      const path = new Path2D();
      let previous = projection.view(trajectory[0].position);
      for (let index = 1; index < trajectory.length; index += 1) {
        const next = projection.view(trajectory[index].position);
        projection.segment(path, previous, next);
        previous = next;
      }
      outlined(context, path, PATH_COLOR, 3);
    }

    if (trajectoryCameras?.length) {
      const frusta = MARKER_COLORS.map(() => new Path2D());
      trajectoryCameras.forEach((pose, index) => {
        const group = index === 0 ? 0 : index === trajectoryCameras.length - 1 ? 2 : 1;
        const depth = guideScale * (group === 1 ? INNER_CAMERA_DEPTH : END_CAMERA_DEPTH);
        addFrustum(frusta[group], projection, pose, aspect, depth);
      });
      frusta.forEach((path, group) => {
        outlined(context, path, MARKER_COLORS[group], group === 1 ? 1 : 2);
      });
    }
  }

  destroy() {
    this.canvas.remove();
  }
}
