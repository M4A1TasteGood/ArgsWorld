"""Serve the interactive ArgsWorld viewer and its single-GPU inference queue."""

import argparse
import gzip
import hashlib
import io
import json
import math
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from camera_path import CameraPathLimitError, camera_aims_at, intermediate_cameras, recorded_cameras


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / 'weights'
MAX_SESSIONS = 4
MAX_PROMPT_LENGTH = 512
MAX_TRAJECTORY_POSES = 12_000
TRAJECTORY_CHUNK_SIZE = 24
VIDEO_WIDTH = 480
VIDEO_FPS = 8
OUTPUT_TYPES = {'points', 'spz'}
NORMALIZATION_MODES = {'auto', 'off'}
DEFAULT_CAMERA = {'position': [0, 0, 0], 'quaternion': [1, 0, 0, 0]}
POINT_FORMAT = np.dtype([('xyz', '<f4', (3,)), ('rgba', 'u1', (4,))])


@dataclass
class RGBVideo:
    start: int
    contents: bytes | None = None
    lock: object = field(default_factory=threading.Lock)


@dataclass
class ViewerSession:
    state: object
    result: dict
    assets: dict
    video: RGBVideo
    trajectory_key: bytes | None = None


def encode_video(frames):
    import imageio.v2 as imageio

    with TemporaryDirectory(prefix='argsworld-rgb-') as temporary:
        path = Path(temporary) / 'direct_rgb.mp4'
        with imageio.get_writer(path, fps=VIDEO_FPS, codec='libx264', pixelformat='yuv420p',
                                macro_block_size=1, output_params=['-movflags', '+faststart']) as writer:
            for frame in frames:
                writer.append_data(frame)
        return path.read_bytes()


def validated_camera(value):
    if not isinstance(value, dict):
        abort(400, 'Provide a camera pose.')

    def vector(name, size):
        values = value.get(name)
        if not isinstance(values, list) or len(values) != size or not all(
            type(item) in (int, float) and -10_000 <= item <= 10_000 for item in values
        ):
            abort(400, f'Invalid camera {name}.')
        return values

    position = vector('position', 3)
    quaternion = vector('quaternion', 4)
    norm = math.hypot(*quaternion)
    if norm < 1e-8:
        abort(400, 'Camera quaternion must be nonzero.')
    camera = {'position': position, 'quaternion': [value / norm for value in quaternion]}
    if 'fov' in value:
        fov = value['fov']
        if type(fov) not in (int, float) or not 0 < fov < 180:
            abort(400, 'Camera field of view must be between 0 and 180 degrees.')
        camera['fov'] = fov
    return camera


def uploaded_image(file):
    if file is None:
        abort(400, 'Choose an image to start.')
    try:
        with Image.open(file.stream) as source:
            if source.width * source.height > 32_000_000:
                abort(413, 'The image exceeds 32 megapixels.')
            return ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        abort(400, 'Could not read the uploaded image.')


def pack_points(xyz, colors, max_points):
    if len(xyz) != len(colors) or xyz.shape[1:] != (3,) or colors.shape[1:] not in ((3,), (4,)):
        raise RuntimeError('Point positions and colors must align.')
    if len(xyz) > max_points:
        indices = np.arange(max_points) * len(xyz) // max_points
        xyz, colors = xyz[indices], colors[indices]
    points = np.empty(len(xyz), dtype=POINT_FORMAT)
    points['xyz'] = xyz
    points['rgba'][:, :3] = colors[:, :3]
    points['rgba'][:, 3] = colors[:, 3] if colors.shape[1] == 4 else 255
    return points


def package_session(session_id, state, previews, cameras, output, model, *, previous=None,
                    intermediate_frames=0, orbit_center=None, trajectory_key=None):
    if len(previews) != len(cameras):
        raise RuntimeError('The model returned an unexpected number of frames.')
    assets = {}
    frames = []
    previous_frames = previous.result['frames'] if previous else []

    def asset(data, mime, extension):
        filename = f'{hashlib.blake2b(data, digest_size=16).hexdigest()}.{extension}'
        if filename not in assets:
            stored = gzip.compress(data, compresslevel=1, mtime=0) if extension == 'bin' else data
            assets[filename] = (stored, mime)
        return url_for('session_asset', session_id=session_id, filename=filename)

    for index, (preview, camera) in enumerate(zip(previews, cameras)):
        if index < len(previous_frames):
            old_frame = previous_frames[index]
            filename = old_frame['rgb'].rsplit('/', 1)[-1]
            assets[filename] = previous.assets[filename]
            frame = {key: old_frame[key] for key in ('rgb', 'width', 'height', 'camera')}
        else:
            jpeg = io.BytesIO()
            image = Image.fromarray(preview.rgb)
            image.save(jpeg, format='JPEG', quality=87)
            frame = {
                'rgb': asset(jpeg.getvalue(), 'image/jpeg', 'jpg'),
                'width': image.width,
                'height': image.height,
                'camera': camera,
            }
        if output == 'points':
            points = pack_points(preview.xyz, preview.colors, model.max_points)
            frame['cloud'] = asset(points.tobytes(), 'application/octet-stream', 'bin')
            frame['pointCount'] = len(points)
        frames.append(frame)

    result = {'sessionId': session_id, 'output': output, 'frames': frames}
    result['normalization'] = 'auto' if state.normalize_first_path else 'off'
    result['sceneDepth'] = model.scene_depth(state)
    result['contextFrames'] = state.inference.world.num_views
    result['contextLimit'] = state.context_limit
    hint = model.camera_hint(state)
    if orbit_center is not None and camera_aims_at(cameras[-1], orbit_center):
        hint['orbitCenter'] = orbit_center
    result['cameraHint'] = hint
    result['video'] = url_for('session_video', session_id=session_id, revision=result['contextFrames'])
    result['intermediateFrames'] = intermediate_frames
    if output == 'spz':
        result['scene'] = asset(model.export_spz(state), 'application/octet-stream', 'spz')
    video_start = previous.result['contextFrames'] if previous else 0
    return ViewerSession(state, result, assets, RGBVideo(start=video_start), trajectory_key)


def create_app(model, *, device):
    app = Flask(__name__, static_folder=None)
    app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024
    inference = threading.Lock()
    sessions = OrderedDict()

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith('/api/'):
            return jsonify(error=error.description), error.code
        return error

    @app.errorhandler(Exception)
    def unexpected_error(error):
        app.logger.error('Request failed', exc_info=error)
        return jsonify(error='ArgsWorld could not complete this render. Try again.'), 500

    @app.get('/')
    def index():
        return send_from_directory(ROOT, 'index.html')

    @app.get('/<any(styles.css,app.js):filename>')
    def viewer_source(filename):
        return send_from_directory(ROOT, filename)

    @app.get('/assets/<path:filename>')
    def viewer_asset(filename):
        return send_from_directory(ROOT / 'assets', filename)

    @app.get('/api/health')
    def health():
        return jsonify(status='ok', modelLoaded=True, device=device)

    @app.post('/api/session')
    def initialize():
        source = request.form.get('source', 'image')
        if source not in {'image', 'text'}:
            abort(400, 'Choose an image or text as the scene source.')
        normalization = request.form.get('normalization', 'auto')
        if normalization not in NORMALIZATION_MODES:
            abort(400, 'Choose Auto or Off for camera normalization.')
        prompt = request.form.get('prompt', '').strip()
        if not prompt:
            abort(400, 'Enter a prompt to generate the first frame.')
        if len(prompt) > MAX_PROMPT_LENGTH:
            abort(400, f'The prompt must be {MAX_PROMPT_LENGTH} characters or fewer.')
        output = request.form.get('output', 'points')
        if output not in OUTPUT_TYPES:
            abort(400, 'Choose RGB depth points or 3D Gaussians (SPZ).')
        camera = DEFAULT_CAMERA
        if request.form.get('camera') is not None:
            try:
                camera = validated_camera(json.loads(request.form['camera']))
            except ValueError:
                abort(400, 'Invalid camera JSON.')
        if source == 'text' and request.files:
            abort(400, 'Remove the uploaded image to start from text.')
        image = uploaded_image(request.files.get('image')) if source == 'image' else None
        session_id = secrets.token_urlsafe(18)
        with inference:
            state, previews = model.initialize(
                image, camera, prompt=prompt, include_points=output == 'points',
                normalize_first_path=normalization == 'auto',
            )
            session = package_session(session_id, state, previews, [camera], output, model)
            sessions[session_id] = session
            if len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
        return jsonify(session.result)

    @app.post('/api/session/<session_id>/render')
    def render(session_id):
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or type(payload.get('frameCount')) is not int:
            abort(400, 'Provide the current frame count and a camera pose or recorded path.')
        trajectory = trajectory_key = None
        if 'trajectory' in payload:
            poses = payload['trajectory']
            if not isinstance(poses, list) or not 2 <= len(poses) <= MAX_TRAJECTORY_POSES:
                abort(400, f'A recorded path needs 2 to {MAX_TRAJECTORY_POSES:,} camera poses.')
            trajectory = [validated_camera(pose) for pose in poses]
            encoded = json.dumps(trajectory, separators=(',', ':')).encode()
            trajectory_key = hashlib.blake2b(encoded, digest_size=16).digest()
            orbit = False
            interpolate = True
            camera = trajectory[-1]
        else:
            orbit = payload.get('orbit', False)
            if type(orbit) is not bool:
                abort(400, 'Invalid orbit flag.')
            interpolate = payload.get('interpolate', True)
            if type(interpolate) is not bool:
                abort(400, 'Invalid interpolation flag.')
            camera = validated_camera(payload.get('camera'))
        with inference:
            session = sessions.get(session_id)
            if session is None:
                abort(404, 'This session has ended. Start a new scene to continue.')
            frames = session.result['frames']
            frame_count = len(frames)
            if payload['frameCount'] == frame_count:
                output = session.result['output']
                hint = session.result['cameraHint']
                orbit_center = hint['orbitCenter'] if orbit else None
                hidden = ()
                options = {}
                used = session.result['contextFrames']
                limit = session.result['contextLimit']
                if used >= limit:
                    abort(409, f'Context limit reached ({used}/{limit} frames).')
                if trajectory is not None:
                    try:
                        samples = recorded_cameras(trajectory, max_samples=limit - used)
                    except CameraPathLimitError:
                        abort(409, f'This path needs more than the {limit - used} remaining model frames.')
                    if not samples:
                        abort(400, 'Move or turn the camera while holding Space to record a path.')
                    hidden = samples[:-1]
                    options['max_chunk_size'] = TRAJECTORY_CHUNK_SIZE
                elif interpolate:
                    try:
                        hidden = intermediate_cameras(frames[-1]['camera'], camera, hint['focusDepth'],
                                                      orbit_center=orbit_center, max_samples=limit - used - 1)
                    except CameraPathLimitError:
                        abort(409, f'This move needs more than the {limit - used} remaining model frames.')
                requested = len(hidden) + 1
                if used + requested > limit:
                    abort(409, f'Context limit reached ({used}/{limit} frames). '
                               f'This render needs {requested} more model frames.')
                state, previews = model.render(session.state, camera, include_points=output == 'points',
                                               intermediate_cameras=hidden, interpolate=interpolate, **options)
                cameras = [frame['camera'] for frame in frames] + [camera]
                session = package_session(session_id, state, previews, cameras, output, model,
                                          previous=session, intermediate_frames=len(hidden), orbit_center=orbit_center,
                                          trajectory_key=trajectory_key)
                sessions[session_id] = session
            elif (payload['frameCount'] != frame_count - 1 or session.trajectory_key != trajectory_key
                  or frames[-1]['camera'] != camera):
                abort(409, 'The frame count changed. Refresh the scene to continue.')
            sessions.move_to_end(session_id)
        return jsonify(session.result)

    @app.get('/api/session/<session_id>/video/<int:revision>.mp4')
    def session_video(session_id, revision):
        session = sessions.get(session_id)
        if session is None or revision != session.result['contextFrames']:
            abort(404)
        video = session.video
        with video.lock:
            if video.contents is None:
                with inference:
                    if sessions.get(session_id) is not session:
                        abort(404)
                    frames = list(model.video_frames(session.state, width=VIDEO_WIDTH, start=video.start))
                if len(frames) != revision - video.start:
                    raise RuntimeError('The decoded video length did not match the latest render.')
                video.contents = encode_video(frames)
            contents = video.contents
        response = send_file(io.BytesIO(contents), mimetype='video/mp4', conditional=True,
                             etag=f'{session_id}-{revision}')
        response.headers['Cache-Control'] = 'private, max-age=31536000, immutable'
        return response

    @app.get('/api/session/<session_id>/assets/<filename>')
    def session_asset(session_id, filename):
        session = sessions.get(session_id)
        asset = session.assets.get(filename) if session else None
        if asset is None:
            abort(404)
        data, mime = asset
        compressed = filename.endswith('.bin')
        accepts_gzip = compressed and request.accept_encodings['gzip'] > 0
        if compressed and not accepts_gzip:
            data = gzip.decompress(data)
        response = Response(data, mimetype=mime)
        if compressed:
            response.vary.add('Accept-Encoding')
        if accepts_gzip:
            response.headers['Content-Encoding'] = 'gzip'
        if filename.endswith('.spz'):
            response.headers['Cache-Control'] = 'private, no-store'
        else:
            response.headers['Cache-Control'] = 'private, max-age=31536000, immutable'
        return response

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ckpt', '--checkpoint', type=Path, default=WEIGHTS / 'argsworld.ckpt',
                        help='ArgsWorld checkpoint file or directory containing model.ckpt.')
    parser.add_argument('--model_id', '--model-dir', type=Path, default=WEIGHTS / 'Wan2.2-TI2V-5B-Diffusers',
                        help='Path to the Wan2.2-TI2V-5B-Diffusers model directory.')
    parser.add_argument('--device', default='auto', help='CUDA device (default: select by free GPU memory).')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8780)
    args = parser.parse_args()
    checkpoint = args.ckpt / 'model.ckpt' if args.ckpt.is_dir() else args.ckpt
    if not checkpoint.is_file():
        parser.error(f'ArgsWorld checkpoint not found: {checkpoint}')
    if not args.model_id.is_dir():
        parser.error(f'Wan model directory not found: {args.model_id}')

    import torch
    from gpu_selection import select_startup_device

    try:
        device = select_startup_device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    print(f'Loading ArgsWorld on {device} ({properties.name})', flush=True)

    from model_adapter import ArgsWorldModel

    model = ArgsWorldModel(checkpoint, args.model_id, device=device)
    app = create_app(model, device=device)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == '__main__':
    main()
