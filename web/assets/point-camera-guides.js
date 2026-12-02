import {
  CAMERA_FACE_TRIANGLES,
  CAMERA_FACE_UVS,
  cameraGuideGeometry,
  guideAtEye,
  guideThumbnail,
} from "./camera-guide-geometry.js";

const vertexSource = `
attribute vec3 position;
attribute vec2 uv;
uniform mat4 clipFromWorld;
varying vec2 vUv;

void main() {
  gl_Position = clipFromWorld * vec4(position, 1.0);
  vUv = uv;
}
`;

const fragmentSource = `
precision mediump float;
uniform sampler2D image;
uniform vec3 tint;
varying vec2 vUv;

void main() {
  gl_FragColor = vec4(texture2D(image, vUv).rgb * tint, 1.0);
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

export function createProgram(gl, vertexSource, fragmentSource) {
  const program = gl.createProgram();
  const vertex = compileShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fragment = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  return program;
}

export class PointCameraGuides {
  constructor(gl, requestDraw) {
    this.gl = gl;
    this.requestDraw = requestDraw;
    this.textures = new Map();
    this.meshes = [];
    this.program = createProgram(gl, vertexSource, fragmentSource);
    this.position = gl.getAttribLocation(this.program, "position");
    this.uv = gl.getAttribLocation(this.program, "uv");
    this.transform = gl.getUniformLocation(this.program, "clipFromWorld");
    this.tint = gl.getUniformLocation(this.program, "tint");
    this.solid = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.solid);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4).fill(255));
  }

  texture(url) {
    if (this.textures.has(url)) return this.textures.get(url);
    this.textures.set(url, null);
    const image = new Image();
    image.onload = () => {
      const { gl } = this;
      if (!gl) return;
      const thumbnail = guideThumbnail(image);
      const texture = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, thumbnail);
      this.textures.set(url, texture);
      this.requestDraw();
    };
    image.src = url;
    return null;
  }

  clearMeshes() {
    for (const { rails, image } of this.meshes) {
      this.gl.deleteBuffer(rails);
      this.gl.deleteBuffer(image);
    }
    this.meshes = [];
  }

  setGuides(guides, guideScale) {
    if (this.guides === guides && this.guideScale === guideScale) return;
    const { gl } = this;
    this.clearMeshes();
    this.meshes = guides.map((guide) => {
      const { corners, edges } = cameraGuideGeometry(guide, guideScale);
      const face = CAMERA_FACE_TRIANGLES.flatMap((index) => [...corners[index], ...CAMERA_FACE_UVS.slice(index * 2, index * 2 + 2)]);
      const rails = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, rails);
      gl.bufferData(gl.ARRAY_BUFFER, edges, gl.STATIC_DRAW);
      const image = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, image);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(face), gl.STATIC_DRAW);
      return { rails, image, railVertices: edges.length / 3 };
    });
    this.guides = guides;
    this.guideScale = guideScale;
  }

  draw(matrix, camera, { guides, highlighted, guideScale }) {
    if (!guides.length) return;
    this.setGuides(guides, guideScale);
    const { gl } = this;
    gl.useProgram(this.program);
    gl.uniformMatrix4fv(this.transform, false, matrix);
    gl.enableVertexAttribArray(this.position);
    for (const [index, guide] of guides.entries()) {
      if (guideAtEye(guide, camera, guideScale)) continue;
      const mesh = this.meshes[index];
      const texture = this.texture(guide.rgb);
      if (texture) {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.uniform3f(this.tint, 1, 1, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, mesh.image);
        gl.enableVertexAttribArray(this.uv);
        gl.vertexAttribPointer(this.position, 3, gl.FLOAT, false, 20, 0);
        gl.vertexAttribPointer(this.uv, 2, gl.FLOAT, false, 20, 12);
        gl.drawArrays(gl.TRIANGLES, 0, CAMERA_FACE_TRIANGLES.length);
        gl.disableVertexAttribArray(this.uv);
      }

      gl.bindTexture(gl.TEXTURE_2D, this.solid);
      if (index === highlighted) gl.uniform3f(this.tint, 0.49, 0.95, 0.86);
      else gl.uniform3f(this.tint, 1, 1, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.rails);
      gl.vertexAttribPointer(this.position, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.TRIANGLES, 0, mesh.railVertices);
    }
    gl.disableVertexAttribArray(this.position);
  }

  destroy() {
    const { gl } = this;
    this.clearMeshes();
    for (const texture of this.textures.values()) gl.deleteTexture(texture);
    this.textures.clear();
    gl.deleteTexture(this.solid);
    gl.deleteProgram(this.program);
    this.gl = null;
  }
}
