export const CAMERA_FACE_TRIANGLES = [0, 1, 2, 0, 2, 3];
export const CAMERA_FACE_UVS = [0, 1, 1, 1, 1, 0, 0, 0];

export function rotateVector(quaternion, vector) {
  const [w, x, y, z] = quaternion;
  const [vx, vy, vz] = vector;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  return [
    vx + w * tx + y * tz - z * ty,
    vy + w * ty + z * tx - x * tz,
    vz + w * tz + x * ty - y * tx,
  ];
}

export function centeredCornerRays(fov, aspect) {
  const y = Math.tan(fov * Math.PI / 360);
  const x = y * aspect;
  return [[-x, y], [x, y], [x, -y], [-x, -y]];
}

export function worldFrustumCorners(pose, rays, depth) {
  return rays.map(([x, y]) =>
    rotateVector(pose.quaternion, [x * depth, y * depth, -depth])
      .map((value, axis) => value + pose.position[axis]));
}

export function guideAtEye(guide, camera, guideScale) {
  return Math.hypot(...guide.position.map((value, axis) => value - camera.position[axis])) <= guideScale * 0.12;
}

function cornerRays(guide) {
  if (guide.fx > 0 && guide.fy > 0 && Number.isFinite(guide.cx) && Number.isFinite(guide.cy)) {
    const left = -guide.cx / guide.fx;
    const right = (guide.width - guide.cx) / guide.fx;
    const top = guide.cy / guide.fy;
    const bottom = (guide.cy - guide.height) / guide.fy;
    return [[left, top], [right, top], [right, bottom], [left, bottom]];
  }
  return centeredCornerRays(guide.fov, guide.width / guide.height);
}

function cross([x, y, z], [a, b, c]) {
  return [y * c - z * b, z * a - x * c, x * b - y * a];
}

function addRail(vertices, start, end, radius) {
  const offset = end.map((value, axis) => value - start[axis]);
  const length = Math.hypot(...offset);
  if (length === 0) return;
  const direction = offset.map((value) => value / length);
  const normal = cross(direction, Math.abs(direction[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]);
  const normalLength = Math.hypot(...normal);
  const tangent = normal.map((value) => value / normalLength);
  const bitangent = cross(direction, tangent);
  const ring = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  const points = [start, end].map((base) => ring.map(([u, v]) =>
    base.map((value, axis) => value + radius * (u * tangent[axis] + v * bitangent[axis]))));
  const [front, back] = points;
  for (let side = 0; side < 4; side += 1) {
    const next = (side + 1) % 4;
    vertices.push(...front[side], ...front[next], ...back[next], ...front[side], ...back[next], ...back[side]);
  }
  CAMERA_FACE_TRIANGLES.forEach((index) => vertices.push(...front[3 - index]));
  CAMERA_FACE_TRIANGLES.forEach((index) => vertices.push(...back[index]));
}

export function cameraGuideGeometry(guide, guideScale) {
  const depth = guideScale * 0.086;
  const radius = depth * 0.021;
  const corners = worldFrustumCorners(guide, cornerRays(guide), depth);
  const edges = [];
  corners.forEach((corner, index) => {
    addRail(edges, guide.position, corner, radius);
    addRail(edges, corner, corners[(index + 1) % corners.length], radius);
  });
  return { corners, edges: new Float32Array(edges) };
}

export function guideThumbnail(image) {
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 320 / Math.max(image.width, image.height));
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas;
}
