function snapshot(camera) {
  return {
    position: [...camera.position],
    quaternion: [...camera.quaternion],
    fov: camera.fov,
  };
}

function samePose(first, second) {
  if (first.fov !== second.fov || first.position.some((value, axis) => value !== second.position[axis])) {
    return false;
  }
  const dot = first.quaternion.reduce((sum, value, axis) => sum + value * second.quaternion[axis], 0);
  const sign = dot < 0 ? -1 : 1;
  return first.quaternion.every((value, axis) => value === sign * second.quaternion[axis]);
}

function unitQuaternion(quaternion) {
  const length = Math.hypot(...quaternion);
  return quaternion.map((value) => value / length);
}

function rotationDegrees(first, second) {
  const dot = first.reduce((sum, value, axis) => sum + value * second[axis], 0);
  const aligned = dot < 0 ? second.map((value) => -value) : second;
  const difference = Math.hypot(...first.map((value, axis) => value - aligned[axis]));
  const sum = Math.hypot(...first.map((value, axis) => value + aligned[axis]));
  return Math.atan2(difference, sum) * (720 / Math.PI);
}

export class TrajectoryRecorder {
  #active = null;
  #completed = [];

  get recording() {
    return this.#active !== null;
  }

  get active() {
    return this.#active?.path ?? null;
  }

  get latest() {
    return this.#completed.at(-1)?.path ?? null;
  }

  get cameras() {
    return (this.#active ?? this.#completed.at(-1))?.cameras ?? null;
  }

  get count() {
    return this.#completed.length;
  }

  begin(camera) {
    if (this.recording) return false;
    const pose = snapshot(camera);
    this.#active = { path: [pose], cameras: [pose], rotation: unitQuaternion(pose.quaternion), degrees: 0, bucket: 0 };
    return true;
  }

  record(camera) {
    const recording = this.#active;
    if (!recording || samePose(recording.path.at(-1), camera)) return;
    const pose = snapshot(camera);
    const rotation = unitQuaternion(pose.quaternion);
    recording.path.push(pose);
    recording.degrees += rotationDegrees(recording.rotation, rotation);
    recording.rotation = rotation;
    // Mirror the server's 3° intervals, including an exact boundary in the preceding interval.
    const bucket = Math.max(1, Math.ceil((recording.degrees - 1e-7) / 3));
    if (bucket === recording.bucket) recording.cameras[recording.cameras.length - 1] = pose;
    else recording.cameras.push(pose);
    recording.bucket = bucket;
  }

  finish(camera) {
    if (!this.recording) return false;
    this.record(camera);
    const recording = this.#active;
    this.#active = null;
    if (recording.path.length < 2) return false;
    this.#completed.push(recording);
    return true;
  }

  undo() {
    if (this.recording) return false;
    return Boolean(this.#completed.pop());
  }

  cancel() {
    this.#active = null;
  }

  clear() {
    this.cancel();
    this.#completed.length = 0;
  }
}
