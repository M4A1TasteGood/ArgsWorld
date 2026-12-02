import { rotateVector } from "./point-view.js";

function multiply([a, b, c, d], [w, x, y, z]) {
  return [
    a * w - b * x - c * y - d * z,
    a * x + b * w + c * z - d * y,
    a * y - b * z + c * w + d * x,
    a * z + b * y - c * x + d * w,
  ];
}

export function sceneOrientation(degrees, center) {
  const angles = degrees.map((value) => (value % 360) * Math.PI / 360);
  const [x, y, z] = angles.map(Math.sin);
  const [cx, cy, cz] = angles.map(Math.cos);
  const rotation = multiply([cz, 0, 0, z], multiply([cy, 0, y, 0], [cx, x, 0, 0]));
  const inverse = rotation.map((value, axis) => axis === 0 ? value : -value);
  const active = angles.some((angle) => angle !== 0);

  function transformPosition(position, quaternion) {
    if (!active) return position;
    const offset = position.map((value, axis) => value - center[axis]);
    return rotateVector(quaternion, offset).map((value, axis) => value + center[axis]);
  }

  function transformCamera(camera, quaternion) {
    if (!active) return camera;
    return {
      ...camera,
      position: transformPosition(camera.position, quaternion),
      quaternion: multiply(quaternion, camera.quaternion),
    };
  }

  return {
    toPreviewPosition: (position) => transformPosition(position, rotation),
    toPreviewCamera: (camera) => transformCamera(camera, rotation),
    toSceneCamera: (camera) => transformCamera(camera, inverse),
    keepsOrbitPlane: Math.abs(rotateVector(inverse, [0, 1, 0])[1]) > 1 - 1e-10,
  };
}
