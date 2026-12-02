"""Select a CUDA device for ArgsWorld."""

import subprocess


def _gpu_load():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}

    load = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[1].isdigit():
            uuid, free_memory, utilization = fields
            load[uuid.lower().removeprefix("gpu-")] = (
                int(free_memory),
                int(utilization) if utilization.isdigit() else 101,
            )
    return load


def select_startup_device(requested="auto"):
    """Return a CUDA ordinal in the process's visible device order."""
    import torch

    device_count = torch.cuda.device_count()
    if not device_count:
        raise RuntimeError("No CUDA GPU is visible to the ArgsWorld server.")

    if requested != "auto":
        try:
            device = torch.device(requested)
        except (RuntimeError, ValueError) as error:
            raise ValueError("Use --device auto or --device cuda:N.") from error
        index = 0 if device.index is None else device.index
        if device.type != "cuda" or index >= device_count:
            raise ValueError(f"{requested} is outside the visible CUDA devices (0–{device_count - 1}).")
        return f"cuda:{index}"

    load = _gpu_load()
    candidates = []
    for index in range(device_count):
        properties = torch.cuda.get_device_properties(index)
        uuid = str(getattr(properties, "uuid", "")).lower().removeprefix("gpu-")
        stats = load.get(uuid)
        if stats is None:
            free_bytes, _ = torch.cuda.mem_get_info(index)
            stats = (free_bytes // (1024 * 1024), 101)
        free_memory, utilization = stats
        # Small driver allocations should not prefer a busy card over an idle one.
        candidates.append((free_memory // 1024, -utilization, free_memory, -index))

    _, _, _, negative_index = max(candidates)
    return f"cuda:{-negative_index}"
