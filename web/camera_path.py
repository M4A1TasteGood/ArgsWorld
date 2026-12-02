"""Sample interpolated and recorded camera paths for rendering."""

import math

import numpy as np


STEP_DEGREES = 3.0
DEFAULT_FOV = 55.0
ANGLE_EPSILON = 1e-7


class CameraPathLimitError(ValueError):
    def __init__(self, max_samples):
        super().__init__(f"The camera path exceeds the available {max_samples} model views.")


def _rotate(quaternion, vector):
    """Rotate an OpenGL camera axis by a unit camera-to-world wxyz quaternion."""
    cross = 2.0 * np.cross(quaternion[1:], vector)
    return vector + quaternion[0] * cross + np.cross(quaternion[1:], cross)


def camera_aims_at(camera, center):
    target = np.asarray(center, dtype=float) - camera["position"]
    distance = float(np.linalg.norm(target))
    forward = _rotate(np.asarray(camera["quaternion"], dtype=float), np.array([0.0, 0.0, -1.0]))
    return distance > 1e-8 and float(np.dot(forward, target)) >= math.cos(math.radians(1)) * distance


def _rotation_arc(start, end):
    cosine = float(np.dot(start, end))
    if cosine < 0.0:
        end = -end
        cosine = -cosine
    tangent = end - cosine * start
    sine = float(np.linalg.norm(tangent))
    if sine < 1e-12:
        return 0.0, lambda fraction: start

    half_angle = math.atan2(sine, cosine)
    tangent /= sine

    def at_fraction(fraction):
        angle = fraction * half_angle
        return math.cos(angle) * start + math.sin(angle) * tangent

    return 2.0 * half_angle, at_fraction


def _linear_path(start, end, scene_depth):
    displacement = end - start
    angle = float(np.linalg.norm(displacement)) / scene_depth
    return angle, lambda fraction: start + fraction * displacement


def _focus_arc(start, end, center):
    """Match the browser's world-Y orbit around the predicted target."""
    start_offset, end_offset = start - center, end - center
    start_radius = math.hypot(start_offset[0], start_offset[2])
    end_radius = math.hypot(end_offset[0], end_offset[2])
    if min(start_radius, end_radius) < 1e-8:
        return None
    start_yaw = math.atan2(start_offset[0], start_offset[2])
    end_yaw = math.atan2(end_offset[0], end_offset[2])
    delta = math.remainder(end_yaw - start_yaw, math.tau)
    radial_move = math.hypot(end_radius - start_radius, end_offset[1] - start_offset[1])
    radial_angle = radial_move / min(start_radius, end_radius)

    def at_fraction(fraction):
        yaw = start_yaw + fraction * delta
        radius = start_radius + fraction * (end_radius - start_radius)
        height = start_offset[1] + fraction * (end_offset[1] - start_offset[1])
        return center + np.array([radius * math.sin(yaw), height, radius * math.cos(yaw)])

    return math.hypot(delta, radial_angle), at_fraction


def _camera_segment(source_camera, target_camera, scene_depth, orbit_center=None):
    start = np.asarray(source_camera["position"], dtype=float)
    end = np.asarray(target_camera["position"], dtype=float)
    start_rotation = np.asarray(source_camera["quaternion"], dtype=float)
    end_rotation = np.asarray(target_camera["quaternion"], dtype=float)
    start_rotation = start_rotation / np.linalg.norm(start_rotation)
    end_rotation = end_rotation / np.linalg.norm(end_rotation)
    if not math.isfinite(scene_depth) or scene_depth <= 0:
        scene_depth = 1.0

    focus_arc = _focus_arc(start, end, np.asarray(orbit_center, dtype=float)) if orbit_center is not None else None
    position_angle, position_at = focus_arc or _linear_path(start, end, scene_depth)
    rotation_angle, rotation_at = _rotation_arc(start_rotation, end_rotation)
    angle = math.degrees(max(position_angle, rotation_angle))
    start_fov = source_camera.get("fov", DEFAULT_FOV)
    end_fov = target_camera.get("fov", DEFAULT_FOV)

    def at_fraction(fraction):
        return {
            "position": position_at(fraction).tolist(),
            "quaternion": rotation_at(fraction).tolist(),
            "fov": start_fov + fraction * (end_fov - start_fov),
        }

    return angle, at_fraction


def intermediate_cameras(source_camera, target_camera, scene_depth, *, orbit_center=None, max_samples=None):
    """Sample interior poses every 3°. The caller supplies the exact endpoint."""
    angle, at_fraction = _camera_segment(source_camera, target_camera, scene_depth, orbit_center)
    # A computed exact multiple can land just above the endpoint due to rounding.
    segments = math.ceil((angle - ANGLE_EPSILON) / STEP_DEGREES)
    if max_samples is not None and max(0, segments - 1) > max_samples:
        raise CameraPathLimitError(max_samples)
    return [at_fraction(index * STEP_DEGREES / angle) for index in range(1, segments)]


def recorded_cameras(waypoints, *, max_samples=None):
    """Keep the last recorded pose in each 3° rotation interval."""
    samples = []
    cumulative = 0.0
    previous_bucket = 0
    moved = False
    for start, end in zip(waypoints, waypoints[1:]):
        start_rotation = start['quaternion']
        end_rotation = end['quaternion']
        dot = sum(a * b for a, b in zip(start_rotation, end_rotation))
        sign = -1 if dot < 0 else 1
        difference = math.hypot(*(a - sign * b for a, b in zip(start_rotation, end_rotation)))
        combined = math.hypot(*(a + sign * b for a, b in zip(start_rotation, end_rotation)))
        cumulative += 4 * math.degrees(math.atan2(difference, combined))
        # A pose at exactly 3°, 6°, etc. ends its interval.
        bucket = max(1, math.ceil((cumulative - ANGLE_EPSILON) / STEP_DEGREES))
        if bucket == previous_bucket:
            samples[-1] = end
        else:
            if max_samples is not None and len(samples) >= max_samples:
                raise CameraPathLimitError(max_samples)
            samples.append(end)
            previous_bucket = bucket
        moved |= (start['position'] != end['position']
                  or start.get('fov', DEFAULT_FOV) != end.get('fov', DEFAULT_FOV))
    return samples if moved or cumulative > ANGLE_EPSILON else []
