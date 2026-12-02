import {
  CAMERA_FACE_TRIANGLES,
  CAMERA_FACE_UVS,
  cameraGuideGeometry,
  guideAtEye,
  guideThumbnail,
  rotateVector,
} from "./camera-guide-geometry.js";
import { TrajectoryOverlay } from "./trajectory-overlay.js";
import {
  ADDRESS_CLAMP_TO_EDGE,
  Application,
  Asset,
  Color,
  createShaderFromCode,
  CULLFACE_NONE,
  Entity,
  FILTER_LINEAR,
  Mesh,
  MeshInstance,
  PostEffect,
  SEMANTIC_POSITION,
  SEMANTIC_TEXCOORD0,
  ShaderMaterial,
  Texture,
} from "./vendor/playcanvas-2.24.0/playcanvas.min.mjs";
import { SpzParser } from "./vendor/playcanvas-2.24.0/spz-parser.mjs";

const COLOR_RESOLVE_VERTEX = `
attribute vec2 vertex_position;
varying vec2 vUv;

void main() {
  gl_Position = vec4(vertex_position, 0.0, 1.0);
  vUv = vertex_position * 0.5 + 0.5;
}
`;
const COLOR_RESOLVE_FRAGMENT = `
uniform highp sampler2D argsworldSplatColor;
varying vec2 vUv;

void main() {
  gl_FragColor = vec4(texture2D(argsworldSplatColor, vUv).rgb, 1.0);
}
`;

class SplatColorResolve extends PostEffect {
  constructor(device) {
    super(device);
    // Blend translucent splats in a float buffer and round only on presentation.
    this.hdr = true;
    this.sceneColor = device.scope.resolve("argsworldSplatColor");
    this.shader = createShaderFromCode(
      device, COLOR_RESOLVE_VERTEX, COLOR_RESOLVE_FRAGMENT, "ArgsWorldSplatColorResolve",
      { vertex_position: SEMANTIC_POSITION },
    );
  }

  render(input, output, rect) {
    this.sceneColor.setValue(input.colorBuffer);
    this.drawQuad(output, this.shader, rect);
  }

  destroy() {
    this.sceneColor.setValue(null);
    this.shader.destroy();
  }
}

const GUIDE_VERTEX = `
precision highp float;
attribute vec3 vertex_position;
uniform mat4 matrix_model;
uniform mat4 matrix_viewProjection;
#ifdef GUIDE_IMAGE
attribute vec2 vertex_texCoord0;
varying vec2 vUv;
#endif

void main() {
  gl_Position = matrix_viewProjection * matrix_model * vec4(vertex_position, 1.0);
#ifdef GUIDE_IMAGE
  vUv = vertex_texCoord0;
#endif
}
`;
const GUIDE_FACE_FRAGMENT = `
precision highp float;
uniform sampler2D guideImage;
varying vec2 vUv;

void main() {
  gl_FragColor = vec4(texture2D(guideImage, vUv).rgb, 1.0);
}
`;
const GUIDE_EDGE_FRAGMENT = `
precision highp float;
uniform vec3 guideColor;

void main() {
  gl_FragColor = vec4(guideColor, 1.0);
}
`;
const GUIDE_WHITE = new Float32Array([0.96, 0.97, 1]);
const GUIDE_HIGHLIGHT = new Float32Array([0.49, 0.95, 0.86]);

function representativeDepth(resource) {
  const centers = resource.centers;
  if (!centers?.length) return null;
  const samples = [];
  const stride = Math.max(1, Math.ceil(centers.length / (3 * 600))) * 3;
  for (let offset = 0; offset < centers.length; offset += stride) {
    const depth = -centers[offset + 2];
    if (Number.isFinite(depth) && depth > 0) samples.push(depth);
  }
  samples.sort((a, b) => a - b);
  return samples[Math.floor(samples.length / 2)] ?? null;
}

export class SpzView {
  constructor(canvas) {
    this.canvas = canvas;
    try {
      this.app = new Application(canvas, {
        devtools: false,
        graphicsDeviceOptions: { alpha: false, antialias: false },
      });
    } catch (error) {
      throw new Error("3DGS rendering requires a working WebGL 2 context.", { cause: error });
    }
    const { app } = this;
    app.graphicsDevice.maxPixelRatio = 2;
    app.loader.getHandler("gsplat").addParser(new SpzParser(app));
    app.autoRender = false;
    app.systems.gsplat.on("frame:request", () => { app.renderNextFrame = true; });
    app.graphicsDevice.on("devicerestored", () => { app.renderNextFrame = true; });

    this.cameraNode = new Entity("Viewfinder camera");
    this.cameraNode.addComponent("camera", { clearColor: new Color(0.055, 0.071, 0.096) });
    app.root.addChild(this.cameraNode);
    const device = app.graphicsDevice;
    if (device.textureHalfFloatRenderable ||
        (device.textureFloatRenderable && device.textureFloatFilterable && device.textureFloatBlendable)) {
      this.colorResolve = new SplatColorResolve(device);
      this.cameraNode.camera.postEffects.addEffect(this.colorResolve);
    }
    this.guideRoot = new Entity("Camera guides");
    app.root.addChild(this.guideRoot);
    this.guides = [];
    this.guideFaceMaterial = new ShaderMaterial({
      uniqueName: "ArgsWorldCameraGuideFace",
      attributes: { vertex_position: SEMANTIC_POSITION, vertex_texCoord0: SEMANTIC_TEXCOORD0 },
      vertexGLSL: `#define GUIDE_IMAGE\n${GUIDE_VERTEX}`,
      fragmentGLSL: GUIDE_FACE_FRAGMENT,
    });
    this.guideFaceMaterial.cull = CULLFACE_NONE;
    this.guideEdgeMaterial = new ShaderMaterial({
      uniqueName: "ArgsWorldCameraGuideEdge",
      attributes: { vertex_position: SEMANTIC_POSITION },
      vertexGLSL: GUIDE_VERTEX,
      fragmentGLSL: GUIDE_EDGE_FRAGMENT,
    });
    this.guideEdgeMaterial.cull = CULLFACE_NONE;
    this.trajectoryOverlay = new TrajectoryOverlay(canvas, rotateVector);
    app.start();
  }

  createGuide(guide, guideScale) {
    const { app } = this;
    const node = new Entity("Camera frustum");
    const { corners, edges } = cameraGuideGeometry(guide, guideScale);
    const faceMesh = new Mesh(app.graphicsDevice);
    faceMesh.setPositions(corners.flat());
    faceMesh.setUvs(0, CAMERA_FACE_UVS);
    faceMesh.setIndices(CAMERA_FACE_TRIANGLES);
    faceMesh.update();
    const edgeMesh = new Mesh(app.graphicsDevice);
    edgeMesh.setPositions(edges);
    edgeMesh.update();
    const face = new MeshInstance(faceMesh, this.guideFaceMaterial);
    const edge = new MeshInstance(edgeMesh, this.guideEdgeMaterial);
    face.visible = false;
    edge.setParameter("guideColor", GUIDE_WHITE);
    node.addComponent("render", { meshInstances: [face, edge], castShadows: false, receiveShadows: false });
    this.guideRoot.addChild(node);

    const image = new Image();
    const record = { guide, node, edge, image, texture: null, highlighted: false };
    image.onload = () => {
      const thumbnail = guideThumbnail(image);
      const texture = new Texture(app.graphicsDevice, {
        width: thumbnail.width,
        height: thumbnail.height,
        mipmaps: false,
        minFilter: FILTER_LINEAR,
        magFilter: FILTER_LINEAR,
        addressU: ADDRESS_CLAMP_TO_EDGE,
        addressV: ADDRESS_CLAMP_TO_EDGE,
        flipY: true,
      });
      texture.setSource(thumbnail);
      record.texture = texture;
      image.onload = null;
      record.image = null;
      face.setParameter("guideImage", texture);
      face.visible = true;
      app.renderNextFrame = true;
    };
    image.src = guide.rgb;
    return record;
  }

  destroyGuide(guide) {
    if (guide.image) guide.image.onload = null;
    guide.node.destroy();
    guide.texture?.destroy();
  }

  updateGuides(camera, { guides, guideScale, highlighted }) {
    this.guideRoot.enabled = guides.length > 0;
    if (!this.guideRoot.enabled) return;

    for (const [index, guide] of guides.entries()) {
      let current = this.guides[index];
      if (current?.guide !== guide) {
        if (current) this.destroyGuide(current);
        current = this.createGuide(guide, guideScale);
        this.guides[index] = current;
      }
      current.node.enabled = !guideAtEye(guide, camera, guideScale);
      const active = index === highlighted;
      if (current.highlighted !== active) {
        current.edge.setParameter("guideColor", active ? GUIDE_HIGHLIGHT : GUIDE_WHITE);
        current.highlighted = active;
      }
    }
    for (const old of this.guides.splice(guides.length)) this.destroyGuide(old);
  }

  async updateScene(url) {
    if (url === this.scene?.url) return this.scene.depth;
    const { app } = this;
    const asset = new Asset("ArgsWorld SPZ", "gsplat", { url });
    const oldPending = this.pending;
    let stop;
    const load = new Promise((resolve, reject) => {
      const failure = (error) => reject(new Error("Could not load the 3DGS scene.", { cause: error }));
      stop = () => failure(new Error("Scene load was cancelled."));
      asset.once("load", resolve);
      asset.once("error", failure);
    });
    this.pending = { asset, stop };
    oldPending?.stop();
    app.assets.add(asset);
    app.assets.load(asset);

    let node;
    try {
      await load;
      if (this.pending?.asset !== asset) throw new Error("Scene load was cancelled.");
      if (!asset.resource?.numSplats) throw new Error("The SPZ file contains no Gaussian splats.");
      node = new Entity("ArgsWorld scene");
      node.addComponent("gsplat", { asset, unified: true });
      const depth = representativeDepth(asset.resource);
      app.root.addChild(node);

      const previous = this.scene;
      this.scene = { url, asset, node, depth };
      if (previous) this.disposeScene(previous);
      app.renderNextFrame = true;
      return depth;
    } catch (error) {
      node?.destroy();
      this.releaseAsset(asset);
      throw error;
    } finally {
      if (this.pending?.asset === asset) this.pending = null;
    }
  }

  releaseAsset(asset) {
    if (this.app.assets?.get(asset.id)) {
      asset.unload();
      this.app.assets.remove(asset);
    }
  }

  disposeScene({ asset, node }) {
    node.destroy();
    this.releaseAsset(asset);
  }

  draw(camera, viewportFov, options) {
    const { sceneDepth } = options;
    const bounds = this.canvas.getBoundingClientRect();
    const { width, height } = bounds;
    if (!width || !height) return;
    this.app.graphicsDevice.resizeCanvas(width, height);
    const [w, x, y, z] = camera.quaternion;
    this.cameraNode.setPosition(...camera.position);
    this.cameraNode.setRotation(x, y, z, w);
    const lens = this.cameraNode.camera;
    lens.fov = viewportFov;
    lens.nearClip = Math.max(0.0001, sceneDepth * 0.006);
    const box = this.scene?.asset.resource?.aabb;
    const extent = box ? box.center.distance(this.cameraNode.getPosition()) + box.halfExtents.length() : 0;
    lens.farClip = Math.max(1000, extent * 1.05);
    this.updateGuides(camera, options);
    this.trajectoryOverlay.draw(camera, viewportFov, options, bounds);
    this.app.renderNextFrame = true;
  }

  destroy() {
    this.trajectoryOverlay.destroy();
    for (const guide of this.guides) this.destroyGuide(guide);
    this.guideRoot.destroy();
    this.guideFaceMaterial.destroy();
    this.guideEdgeMaterial.destroy();
    this.pending?.stop();
    this.pending = null;
    if (this.scene) this.disposeScene(this.scene);
    this.scene = null;
    if (this.colorResolve) {
      this.cameraNode.camera.postEffects.removeEffect(this.colorResolve);
      this.colorResolve.destroy();
    }
    this.app.destroy();
  }
}
