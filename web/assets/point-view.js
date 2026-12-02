import { rotateVector } from "./camera-guide-geometry.js";
import { createProgram, PointCameraGuides } from "./point-camera-guides.js";
import { TrajectoryOverlay } from "./trajectory-overlay.js";

export { rotateVector };

const vertexSource = `
attribute vec3 position;
attribute vec4 color;
uniform mat4 clipFromWorld;
uniform float pointSize;
uniform float maxPointSize;
uniform float sceneDepth;
varying vec4 vColor;

void main() {
  gl_Position = clipFromWorld * vec4(position, 1.0);
  float relativeDepth = sceneDepth / max(gl_Position.w, sceneDepth * 0.25);
  float depthScale = clamp(pow(relativeDepth, 0.25), 0.92, 1.19);
  gl_PointSize = clamp(pointSize * depthScale, 1.0, maxPointSize);
  vColor = color;
}
`;

const fragmentSource = `
precision mediump float;
varying vec4 vColor;

void main() {
  vec2 radius = gl_PointCoord * 2.0 - 1.0;
  if (vColor.a == 0.0 || dot(radius, radius) > 1.0) discard;
  gl_FragColor = vColor;
}
`;

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function clipFromWorld(camera, aspect, fov, near) {
  const right = rotateVector(camera.quaternion, [1, 0, 0]);
  const up = rotateVector(camera.quaternion, [0, 1, 0]);
  const back = rotateVector(camera.quaternion, [0, 0, 1]);
  const yScale = 1 / Math.tan(fov * Math.PI / 360);
  const xScale = yScale / aspect;
  const offset = camera.position;
  return new Float32Array([
    xScale * right[0], yScale * up[0], -back[0], -back[0],
    xScale * right[1], yScale * up[1], -back[1], -back[1],
    xScale * right[2], yScale * up[2], -back[2], -back[2],
    -xScale * dot(right, offset), -yScale * dot(up, offset),
    dot(back, offset) - 2 * near, dot(back, offset),
  ]);
}

export class PointView {
  constructor(canvas, requestDraw) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: false, antialias: false });
    if (!gl) {
      throw new Error("Point clouds require WebGL.");
    }
    this.gl = gl;
    this.clouds = new Map();

    const program = createProgram(gl, vertexSource, fragmentSource);
    this.program = program;
    this.position = gl.getAttribLocation(program, "position");
    this.color = gl.getAttribLocation(program, "color");
    this.transform = gl.getUniformLocation(program, "clipFromWorld");
    this.pointSize = gl.getUniformLocation(program, "pointSize");
    this.maxPointSize = gl.getUniformLocation(program, "maxPointSize");
    this.sceneDepth = gl.getUniformLocation(program, "sceneDepth");
    this.pointSizeLimit = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    // The depth test keeps the nearest sample. Composite its coverage once over the canvas background.
    gl.clearColor(0, 0, 0, 0);
    this.cameraGuides = new PointCameraGuides(gl, requestDraw);
    this.trajectoryOverlay = new TrajectoryOverlay(canvas, rotateVector);
    canvas.style.backgroundColor = "#0e1218";
  }

  hasCloud(url) {
    return this.clouds.has(url);
  }

  updateClouds(urls, uploads) {
    const gl = this.gl;
    const clouds = new Map();
    const allocated = [];
    try {
      for (const url of urls) {
        const stored = this.clouds.get(url);
        if (stored) {
          clouds.set(url, stored);
          continue;
        }
        const bytes = uploads.get(url);
        const handle = gl.createBuffer();
        if (!handle) throw new Error("Could not allocate depth point cloud buffers.");
        allocated.push(handle);
        gl.bindBuffer(gl.ARRAY_BUFFER, handle);
        gl.bufferData(gl.ARRAY_BUFFER, bytes, gl.STATIC_DRAW);
        clouds.set(url, { handle, count: bytes.byteLength / 16 });
      }
      if (allocated.length && gl.getError() !== gl.NO_ERROR) {
        throw new Error("Could not upload depth point clouds to WebGL.");
      }
    } catch (error) {
      for (const handle of allocated) gl.deleteBuffer(handle);
      throw error;
    }
    for (const [url, { handle }] of this.clouds) {
      if (!clouds.has(url)) gl.deleteBuffer(handle);
    }
    this.clouds = clouds;
  }

  destroy() {
    this.trajectoryOverlay.destroy();
    this.cameraGuides.destroy();
    this.canvas.style.removeProperty("background-color");
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }

  drawCloud(handle, count) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, handle);
    gl.vertexAttribPointer(this.position, 3, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(this.color, 4, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.drawArrays(gl.POINTS, 0, count);
  }

  draw(camera, viewportFov, options) {
    const { aspect, sceneDepth } = options;
    const { canvas, gl } = this;
    const bounds = canvas.getBoundingClientRect();
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.round(bounds.width * scale));
    const height = Math.max(1, Math.round(bounds.height * scale));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const projection = clipFromWorld(camera, width / height, viewportFov, Math.max(0.0001, sceneDepth * 0.006));
    if (this.clouds.size) {
      gl.useProgram(this.program);
      gl.enableVertexAttribArray(this.position);
      gl.enableVertexAttribArray(this.color);
      gl.uniformMatrix4fv(this.transform, false, projection);
      const apertureFov = camera.fov ?? viewportFov;
      const apertureHeight = height * Math.tan(apertureFov * Math.PI / 360) / Math.tan(viewportFov * Math.PI / 360);
      const apertureArea = apertureHeight * Math.min(apertureHeight * aspect, width);
      gl.uniform1f(this.maxPointSize, Math.min(this.pointSizeLimit, 4 * scale));
      gl.uniform1f(this.sceneDepth, sceneDepth);
      for (const { handle, count } of this.clouds.values()) {
        if (!count) continue;
        const diameter = 1.8 * Math.sqrt(apertureArea / count);
        gl.uniform1f(this.pointSize, diameter);
        this.drawCloud(handle, count);
      }
      gl.disableVertexAttribArray(this.position);
      gl.disableVertexAttribArray(this.color);
    }
    this.cameraGuides.draw(projection, camera, options);
    this.trajectoryOverlay.draw(camera, viewportFov, options, bounds);
  }
}
