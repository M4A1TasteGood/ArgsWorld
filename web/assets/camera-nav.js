import { rotateVector } from "./point-view.js";

const orbitStep = Math.PI / 60;

export function lookRotation(yaw, pitch) {
  const y = Math.cos(yaw / 2);
  const s = Math.sin(yaw / 2);
  const p = Math.cos(pitch / 2);
  const t = Math.sin(pitch / 2);
  return [y * p, y * t, s * p, -s * t];
}

export function cameraHint(camera, predicted, fallbackDepth) {
  const depth = predicted?.focusDepth;
  const focusDepth = Number.isFinite(depth) && depth > 0 ? depth : fallbackDepth;
  const center = predicted?.orbitCenter;
  if (Array.isArray(center) && center.length === 3 && center.every(Number.isFinite)) {
    return { focusDepth, orbitCenter: center };
  }
  const offset = rotateVector(camera.quaternion, [0, 0, -focusDepth]);
  return { focusDepth, orbitCenter: camera.position.map((value, axis) => value + offset[axis]) };
}

export function orbitCamera(camera, center, steps) {
  const dx = camera.position[0] - center[0];
  const dz = camera.position[2] - center[2];
  if (Math.hypot(dx, dz) < 1e-8) return camera;

  const angle = steps * orbitStep;
  const x = dx * Math.cos(angle) + dz * Math.sin(angle);
  const z = dz * Math.cos(angle) - dx * Math.sin(angle);
  const y = camera.position[1];
  const yaw = Math.atan2(x, z);
  const pitch = Math.atan2(center[1] - y, Math.hypot(x, z));
  return { ...camera, position: [center[0] + x, y, center[2] + z], quaternion: lookRotation(yaw, pitch) };
}

export function translateCamera(camera, hint, [lateral, vertical, dolly], steps) {
  const step = Math.min(1.2, Math.max(0.01, hint.focusDepth * 0.06)) * steps;
  const right = rotateVector(camera.quaternion, [1, 0, 0]);
  const forward = rotateVector(camera.quaternion, [0, 0, -1]);
  const position = camera.position.map(
    (value, axis) => value + (right[axis] * lateral - forward[axis] * dolly) * step,
  );
  position[1] += vertical * step;
  return { ...camera, position };
}
