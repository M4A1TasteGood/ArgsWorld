"""Interactive ArgsWorld inference, RGB previews, and compressed Gaussian export."""

from copy import copy
from dataclasses import dataclass, replace
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
import torch
from gsplat import rasterization

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ar_core import (
    GEN_IN_CHANNELS,
    STATIC_PREFIX,
    ARFlashWorld,
    ARGaussianWorld,
    ARWorldSession,
    LatentCodec,
    build_recon_decoder,
    build_timesteps,
    build_transformer,
    build_vae,
)
from ar_export import direct_video_frames, export_spz
from ar_reference import pack_reference_latents
from infer_ar import crop_transform, json_cameras, load_argsworld_weights
from utils import matrix_to_quaternion, quaternion_to_matrix


# The decoder uses a 0.01 scale for a single view.
VIEWER_UNIT = 0.01
DEFAULT_FOV = 55.0
MIN_OPACITY = 0.01
MIN_POINT_ALPHA = 0.2
TEXT_LENGTH = 512
CONTEXT_LIMIT = 160
MIN_BASELINE_FRACTION = 0.1
# SPZ positions use signed 24-bit integers with 12 fractional bits.
SPZ_MAX_ABS_POSITION = 2047.999


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    xyz: np.ndarray
    colors: np.ndarray
    focus_depth: float | None = None


class ContextLimitError(ValueError):
    pass


@dataclass(frozen=True)
class Session:
    inference: ARWorldSession
    viewer_rotation: torch.Tensor
    viewer_origin: torch.Tensor
    rgb_frames: tuple[np.ndarray, ...]
    context_limit: int = CONTEXT_LIMIT
    depth: float | None = None
    visible_indices: tuple[int, ...] = ()
    focus_depth: float | None = None
    reference_latent: torch.Tensor | None = None
    rng_state: torch.Tensor | None = None
    camera_scale: float = VIEWER_UNIT * 0.01
    viewer_unit: float = VIEWER_UNIT
    normalize_first_path: bool = True


def _sh_basis(directions):
    """Real SH bands 1 and 2 in gsplat order, up to a factor per band."""
    x, y, z = directions.unbind(dim=-1)
    linear = torch.stack((-y, z, -x), dim=-1)
    quadratic = torch.stack((
        x * y,
        -y * z,
        (2 * z.square() - x.square() - y.square()) / (2 * math.sqrt(3)),
        -x * z,
        (x.square() - y.square()) / 2,
    ), dim=-1)
    return linear, quadratic


def _rotate_gaussians(gaussians, rotation):
    """Rotate the ArgsWorld Gaussian centers, orientations and view-dependent color."""
    if gaussians.shape[1] != 38:
        raise ValueError("ArgsWorld Gaussian export expects spherical harmonics degree 2")
    gaussians[:, :3] = gaussians[:, :3] @ rotation.T

    w, x, y, z = matrix_to_quaternion(rotation)
    w0, x0, y0, z0 = gaussians[:, 7:11].unbind(dim=-1)
    gaussians[:, 7:11] = torch.stack((
        w * w0 - x * x0 - y * y0 - z * z0,
        w * x0 + x * w0 + y * z0 - z * y0,
        w * y0 - x * z0 + y * w0 + z * x0,
        w * z0 + x * y0 - y * x0 + z * w0,
    ), dim=-1)

    # Find the change of basis separately in each band. A viewer direction d
    # corresponds to d @ rotation in the original Gaussian coordinate frame.
    axes = torch.eye(3, dtype=rotation.dtype, device=rotation.device)
    diagonal = rotation.new_tensor([(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
    coeffs = gaussians[:, 11:].reshape(-1, 9, 3)
    linear = torch.linalg.solve(_sh_basis(axes)[0], _sh_basis(axes @ rotation)[0])
    quadratic = torch.linalg.solve(_sh_basis(diagonal)[1], _sh_basis(diagonal @ rotation)[1])
    coeffs[:, 1:4] = linear @ coeffs[:, 1:4]
    coeffs[:, 4:9] = quadratic @ coeffs[:, 4:9]


class ArgsWorldModel:
    context_limit = CONTEXT_LIMIT

    def __init__(
        self,
        checkpoint,
        model_id,
        *,
        width=704,
        height=480,
        device="cuda",
        decode_batch=2,
        max_points=120_000,
    ):
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("Width and height must be positive multiples of 32")
        if decode_batch < 1 or max_points < 1:
            raise ValueError("Decode batch size and point limit must be positive")
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("ArgsWorld inference requires a CUDA device")
        self.width, self.height = width, height
        self.max_points = max_points
        self.model_id = str(model_id)

        gen_weights, recon_weights = load_argsworld_weights(checkpoint)
        generator = build_transformer(
            self.model_id, GEN_IN_CHANNELS, gen_weights, self.device, dtype=torch.bfloat16
        ).eval().requires_grad_(False)
        del gen_weights
        vae = build_vae(self.model_id)
        codec = LatentCodec(vae).to(self.device)
        recon = build_recon_decoder(
            vae, recon_weights, network_checkpointing=False, render_checkpointing=False
        ).to(self.device).eval().requires_grad_(False)
        del recon_weights
        timesteps = build_timesteps(self.model_id).to(self.device)
        opts = dict(vae_micro_batch=1, recon_micro_batch_nograd=decode_batch)
        self.model = ARFlashWorld(generator, recon, codec, timesteps, **opts)
        from transformers import AutoTokenizer, UMT5EncoderModel

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, subfolder="tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            self.model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ).to(self.device).eval().requires_grad_(False)

    @torch.no_grad()
    def _prompt_embedding(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a prompt to start a session")
        tokens = self.tokenizer(
            [STATIC_PREFIX + prompt.strip()],
            truncation=True,
            max_length=TEXT_LENGTH,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        ).to(self.device)
        embedding = self.text_encoder(tokens.input_ids, tokens.attention_mask).last_hidden_state.float()
        # Match the CLI's zero padding for unused token slots.
        return torch.nn.functional.pad(embedding, (0, 0, 0, TEXT_LENGTH - embedding.shape[1]))

    def _camera(self, camera):
        camera = {} if camera is None else camera
        fov = float(camera.get("fov", DEFAULT_FOV))
        if not 0 < fov < 180:
            raise ValueError("Camera vertical field of view must be between 0 and 180 degrees")
        focal = self.height / (2 * math.tan(math.radians(fov) / 2))
        entry = {
            "position": camera.get("position", [0, 0, 0]),
            "quaternion": camera.get("quaternion", [1, 0, 0, 0]),
            "fx": focal,
            "fy": focal,
            "cx": self.width / 2,
            "cy": self.height / 2,
        }
        return json_cameras([entry], self.height, self.width).to(self.device)

    def _encode_reference(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        left, top, width, height, _, _ = crop_transform(*image.size, self.height, self.width)
        image = image.crop((left, top, left + width, top + height))
        image = image.resize((self.width, self.height), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(image)).to(device=self.device, dtype=torch.float32)
        pixels = pixels.permute(2, 0, 1)[None, None] / 127.5 - 1
        return pack_reference_latents(self.model.codec.encode(pixels, micro_batch=1), [0])

    @torch.no_grad()
    def initialize(self, image: Image.Image | None, camera=None, *, prompt: str,
                   include_points=True, normalize_first_path=True):
        """Start a scene from one image or from text."""
        text_embedding = self._prompt_embedding(prompt)
        camera = self._camera(camera)

        with torch.random.fork_rng(devices=[self.device]), torch.cuda.device(self.device):
            torch.cuda.manual_seed(0)
            reference_latent = None
            if image is not None:
                reference_latent = self._encode_reference(image)
            inference = ARWorldSession(
                self.model,
                text_embedding,
                self.height,
                self.width,
                chunk_size=1,
                image_latent=reference_latent,
            )
            session = Session(
                inference,
                quaternion_to_matrix(camera[0, :4]),
                camera[0, 4:7].clone(),
                (),
                reference_latent=reference_latent,
                normalize_first_path=normalize_first_path,
            )
            # Establish an identity reference in model coordinates. The
            # viewer's initial pose is reapplied for incoming cameras and XYZ.
            camera[0, :7] = camera.new_tensor([1, 0, 0, 0, 0, 0, 0])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inference.extend(camera)
            if reference_latent is None:
                # Use the generated view as the reference when starting the first camera path.
                _, latents, _ = inference.world.history()
                session = replace(session, reference_latent=latents[:, 0].unsqueeze(0))
            return self._finish_view(session, include_points)

    @torch.no_grad()
    def render(self, session, camera, *, include_points=True, intermediate_cameras=(), interpolate=True,
               max_chunk_size=None):
        hidden = tuple(intermediate_cameras) if interpolate else ()
        requested_views = session.inference.world.num_views + len(hidden) + 1
        if requested_views > session.context_limit:
            raise ContextLimitError(
                f"This render requires {requested_views} context views. The limit is {session.context_limit}."
            )
        inference = copy(session.inference)
        cameras = torch.cat([self._relative_camera(session, pose) for pose in (*hidden, camera)])
        reference_latent = session.reference_latent if interpolate else None
        if reference_latent is not None:
            # Use the preview's focus hint and condition the first camera path
            # on the reference view, whether uploaded or generated.
            cameras = torch.cat((inference.world.all_cams()[:1], cameras))
            inference.world = ARGaussianWorld()
            inference.image_latent = reference_latent
        else:
            # Generation rebinds the world tensors. Keep the previous session intact on failure.
            inference.world = copy(inference.world)
        session = replace(session, inference=inference, reference_latent=reference_latent)
        with torch.random.fork_rng(devices=[self.device]), torch.cuda.device(self.device):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                session = self._generate_path(session, cameras, max_chunk_size=max_chunk_size)
            return self._finish_view(session, include_points)

    def _generate_path(self, session, cameras, *, max_chunk_size=None):
        if session.rng_state is None:
            torch.cuda.manual_seed(0)
        else:
            torch.cuda.set_rng_state(session.rng_state, self.device)

        inference = session.inference
        camera_scale = session.camera_scale
        viewer_unit = session.viewer_unit
        depth = session.depth
        rebase = False
        if session.reference_latent is not None:
            focus_depth = session.focus_depth or session.depth or 1.0
            baseline = cameras[:, 4:7].norm(dim=-1).max().item()
            # Auto uses the full first path when it moves far enough for a stable scale.
            rebase = session.normalize_first_path and baseline >= MIN_BASELINE_FRACTION * focus_depth
            if rebase:
                camera_scale = 1.0 / focus_depth
                inference.ref_w2c = inference.T_norm = None
            depth = None

        cameras[:, 4:7].mul_(camera_scale)
        inference.chunk_size = len(cameras) if max_chunk_size is None else min(len(cameras), max_chunk_size)
        inference.extend(cameras)
        if rebase:
            viewer_unit = camera_scale / (inference.T_norm.item() + 0.01)
        return replace(session, camera_scale=camera_scale, viewer_unit=viewer_unit, depth=depth,
                       reference_latent=None, rng_state=torch.cuda.get_rng_state(self.device))

    def _relative_camera(self, session, camera):
        camera = self._camera(camera)
        initial_rotation = session.viewer_rotation
        relative_rotation = initial_rotation.T @ quaternion_to_matrix(camera[0, :4])
        camera[0, :4] = matrix_to_quaternion(relative_rotation)
        camera[0, 4:7] = (camera[0, 4:7] - session.viewer_origin) @ initial_rotation
        return camera

    @torch.no_grad()
    def scene_depth(self, session):
        """Estimate the initial camera's median forward depth in viewer units."""
        if session.depth is not None:
            return session.depth
        world = session.inference.world
        gaussians = world.all_gaussians()
        first = gaussians[:len(gaussians) // world.num_views]
        stride = max(1, math.ceil(len(first) / 4096))
        sample = first[::stride]
        depth = -sample[:, 2] / session.viewer_unit
        valid = torch.isfinite(depth) & (depth > 0) & (sample[:, 3] >= MIN_OPACITY)
        depth = depth[valid]
        return depth.median().item() if len(depth) else 1.0

    @torch.no_grad()
    def camera_hint(self, session):
        """Latest endpoint focus distance and its target in viewer coordinates."""
        depth = session.focus_depth if session.focus_depth is not None else self.scene_depth(session)
        pose = session.inference.world.all_cams()[session.visible_indices[-1]]
        forward = -quaternion_to_matrix(pose[:4])[:, 2]
        target = pose[4:7] / session.viewer_unit + depth * forward
        center = target @ session.viewer_rotation.T + session.viewer_origin
        return {"focusDepth": depth, "orbitCenter": center.cpu().tolist()}

    def video_frames(self, session, *, width=None, start=0):
        """Yield direct RGB for every sampled camera, including hidden path poses."""
        if width is not None and (width < 2 or width % 2):
            raise ValueError("Video width must be a positive even number")
        height = None if width is None else max(2, 2 * round(self.height * width / (2 * self.width)))
        _, latents, _ = session.inference.world.history()
        count = latents.shape[1]
        if type(start) is not int or not 0 <= start <= count:
            raise ValueError("Video start index must be within the generated sequence")
        visible = dict(zip(session.visible_indices, session.rgb_frames, strict=True))
        index = start
        while index < count:
            rgb = visible.get(index)
            if rgb is not None:
                frames = (rgb,)
            else:
                end = index + 1
                while end < min(count, index + 4) and end not in visible:
                    end += 1
                frames = direct_video_frames(self.model.codec, latents[None, :, index:end], frames_per_view=1)
            for frame in frames:
                if width is not None and frame.shape[1] != width:
                    frame = np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BICUBIC))
                yield frame
            index += len(frames)

    @torch.no_grad()
    def export_spz(self, session):
        """Encode the latest complete Gaussian scene in the viewer's world coordinates."""
        gaussians = session.inference.world.all_gaussians().to(device="cpu", dtype=torch.float32, copy=True)
        rotation = session.viewer_rotation.cpu()
        if not torch.equal(rotation, torch.eye(3, dtype=rotation.dtype)):
            _rotate_gaussians(gaussians, rotation)
        gaussians[:, :3].div_(session.viewer_unit).add_(session.viewer_origin.cpu())
        gaussians[:, 4:7].div_(session.viewer_unit)
        representable = (gaussians[:, :3].abs() <= SPZ_MAX_ABS_POSITION).all(dim=-1)
        if not bool(representable.all()):
            gaussians = gaussians[representable]

        with TemporaryDirectory(prefix="argsworld-spz-") as directory:
            path = Path(directory) / "scene.spz"
            export_spz(path, gaussians)
            return path.read_bytes()

    def _finish_view(self, session, include_points):
        world = session.inference.world
        cameras, latents, _ = world.history()
        rgb = direct_video_frames(self.model.codec, latents[None, :, -1:], frames_per_view=1)
        rgb_frames = (*session.rgb_frames, *rgb)
        visible_indices = (*session.visible_indices, world.num_views - 1)
        session = replace(session, rgb_frames=rgb_frames, visible_indices=visible_indices)
        if include_points:
            depth = self.scene_depth(session)
            gaussians = world.all_gaussians()
            splats = (
                gaussians[:, :3].contiguous().div_(session.viewer_unit),
                gaussians[:, 7:11].contiguous(),
                gaussians[:, 4:7].contiguous().div_(session.viewer_unit),
                gaussians[:, 3].contiguous(),
                gaussians[:, 11:].contiguous().reshape(len(gaussians), -1, 3),
            )
            # Camera, latent, and feature history suffice to resume inference.
            world.gaussians = []
            del gaussians
            frames = [
                self._point_frame(session, frame, cameras[index], splats, measure_focus=index == visible_indices[-1])
                for index, frame in zip(visible_indices, rgb_frames, strict=True)
            ]
            focus = frames[-1].focus_depth
            return replace(session, depth=depth, focus_depth=depth if focus is None else focus), frames

        xyz = np.empty((0, 3), dtype=np.float32)
        colors = np.empty((0, 3), dtype=np.uint8)
        gaussians = world.all_gaussians()
        last_view = gaussians[-(len(gaussians) // world.num_views):]
        session = replace(session, focus_depth=self._gaussian_focus_depth(cameras[-1], last_view, session.viewer_unit))
        return session, [Frame(frame, xyz, colors) for frame in rgb_frames]

    @staticmethod
    def _central_depth(depth, dx, dy):
        """Prefer foreground near the principal point, with a wider fallback."""
        for radius in (0.16, 0.32):
            central = depth[(dx.abs() < radius) & (dy.abs() < radius)]
            if len(central) >= 16:
                return central.median().item()
        return depth.median().item() if len(depth) else None

    def _gaussian_focus_depth(self, pose, gaussians, viewer_unit):
        camera_xyz = (gaussians[:, :3] - pose[4:7]) @ quaternion_to_matrix(pose[:4])
        depth = -camera_xyz[:, 2]
        fx, fy, cx, cy = pose[7:11]
        dx = camera_xyz[:, 0] / depth * fx
        dy = -camera_xyz[:, 1] / depth * fy
        valid = (
            torch.isfinite(depth) & (depth > 0) & (gaussians[:, 3] >= MIN_POINT_ALPHA)
            & (dx + cx >= 0) & (dx + cx < 1) & (dy + cy >= 0) & (dy + cy < 1)
        )
        return self._central_depth(depth[valid] / viewer_unit, dx[valid], dy[valid])

    def _point_frame(self, session, rgb, pose, splats, *, measure_focus=False):
        height = max(1, min(self.max_points, math.isqrt(self.max_points * self.height // self.width)))
        width = self.max_points // height
        rotation = quaternion_to_matrix(pose[:4])
        position = pose[4:7] / session.viewer_unit

        # The model stores OpenGL c2w cameras. gsplat projects with a
        # positive-forward y-down w2c camera, matching models/render.py.
        view = torch.eye(4, dtype=pose.dtype, device=pose.device)
        view[:3, :3] = rotation.T
        view[:3, 3] = -(rotation.T @ position)
        view[1:3].neg_()
        fx, fy, cx, cy = pose[7:11] * pose.new_tensor((width, height, width, height))
        intrinsics = torch.eye(3, dtype=pose.dtype, device=pose.device)
        intrinsics[0, 0], intrinsics[1, 1] = fx, fy
        intrinsics[0, 2], intrinsics[1, 2] = cx, cy

        raster, alpha, _ = rasterization(
            *splats,
            view[None],
            intrinsics[None],
            width, height,
            near_plane=0.01,
            far_plane=1000.0 / session.viewer_unit,
            sh_degree=math.isqrt(splats[-1].shape[1]) - 1,
            render_mode="RGB+ED",
            backgrounds=pose.new_zeros((1, 3)),
        )
        depth = raster[0, :, :, 3]
        alpha = alpha[0, :, :, 0]
        valid = torch.isfinite(depth) & (depth > 0) & (alpha >= MIN_POINT_ALPHA)
        y, x = valid.nonzero(as_tuple=True)
        z = depth[y, x]
        camera_points = torch.stack(((x + 0.5 - cx) * z / fx, -(y + 0.5 - cy) * z / fy, -z), dim=-1)
        model_points = camera_points @ rotation.T + position
        xyz = model_points @ session.viewer_rotation.T + session.viewer_origin
        # Keep straight RGB and the coverage from the Gaussian projection used for depth.
        coverage = alpha[y, x, None]
        rgba = torch.cat((raster[0, y, x, :3] / coverage, coverage), dim=-1)
        colors = (rgba.clamp(0, 1) * 255).round().byte()
        focus = self._central_depth(z, (x + 0.5 - cx) / width, (y + 0.5 - cy) / height) if measure_focus else None
        return Frame(rgb, xyz.cpu().numpy(), colors.cpu().numpy(), focus)
