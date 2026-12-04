# SPDX-License-Identifier: Apache-2.0
"""Per-user GPU allowlist from the administrators' systemd drop-ins.

Administrators restrict a Linux user to certain GPUs with a drop-in for that
user's slice, for example ``/etc/systemd/system/user-1043.slice.d/50-gpu.conf``::

    [Slice]
    DevicePolicy=closed
    DeviceAllow=/dev/nvidia2 rw
    DeviceAllow=/dev/nvidiactl rw

That file is the single source of truth: GPUBK reads it and lets the user book
only the allowed GPUs. The device minors in ``DeviceAllow`` are mapped to GPUBK
indices through ``/proc/driver/nvidia/gpus/*/information``, which is readable by
everyone and unaffected by cgroups. The same proc files give the physical
index -> UUID mapping that ``CUDA_VISIBLE_DEVICES`` needs, because inside a
restricted slice NVML and CUDA renumber the visible GPUs from 0.

Nothing here is cached: administrators add and change drop-ins at any time.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config, GpuAccessRoots
from .gpu import GpuSnapshot, cuda_visible_device_tokens
from .models import BookingError

MAX_DROPIN_BYTES = 64 * 1024
# systemd names char devices by their /proc/devices entry; the NVIDIA driver
# registers its GPU nodes as "nvidia-frontend" (older drivers: "nvidia").
NVIDIA_CHAR_NAMES = ("nvidia-frontend", "nvidia")
_CLOSED_POLICIES = frozenset({"closed", "strict"})


DEFAULT_ROOTS = GpuAccessRoots()


def roots_for(config: Config) -> GpuAccessRoots:
    return config.gpu_access_roots or DEFAULT_ROOTS


@dataclass(frozen=True)
class ProcDevice:
    index: int
    minor: int
    uuid: str
    bus_id: str


def read_proc_devices(roots: GpuAccessRoots) -> Tuple[ProcDevice, ...]:
    """Return the driver's GPUs in PCI bus order (the GPUBK/nvidia-smi index order)."""
    found = []
    try:
        entries = sorted(item for item in roots.nvidia_proc_gpus.iterdir() if item.is_dir())
    except OSError:
        return ()
    for entry in entries:
        try:
            text = (entry / "information").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        fields = {}
        for line in text.splitlines():
            key, separator, value = line.partition(":")
            if separator:
                fields.setdefault(key.strip(), value.strip())
        try:
            minor = int(fields["Device Minor"])
        except (KeyError, ValueError):
            continue
        uuid = fields.get("GPU UUID", "")
        bus_id = fields.get("Bus Location", entry.name).lower()
        found.append((bus_id, minor, uuid))
    found.sort()
    return tuple(
        ProcDevice(index=index, minor=minor, uuid=uuid, bus_id=bus_id)
        for index, (bus_id, minor, uuid) in enumerate(found)
    )


@dataclass(frozen=True)
class DevicePolicy:
    """Effective GPU device rules of one user slice."""

    closed: bool = False
    all_gpus: bool = False
    patterns: Tuple[str, ...] = ()
    sources: Tuple[str, ...] = ()


def read_device_policy(uid: int, roots: GpuAccessRoots) -> DevicePolicy:
    """Merge the drop-ins of ``user-.slice`` and ``user-<uid>.slice`` as systemd does."""
    policy = "auto"
    allow: List[str] = []
    sources: List[str] = []
    for unit in ("user-.slice.d", f"user-{uid}.slice.d"):
        for path in _dropin_files(unit, roots):
            try:
                if path.stat().st_size > MAX_DROPIN_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sources.append(str(path))
            policy = _apply_dropin(text, policy, allow)
    closed = policy in _CLOSED_POLICIES
    all_gpus = closed and any(_covers_all_gpus(item) for item in allow)
    return DevicePolicy(
        closed=closed,
        all_gpus=all_gpus,
        patterns=tuple(allow),
        sources=tuple(sources),
    )


def _dropin_files(unit_dir: str, roots: GpuAccessRoots) -> List[Path]:
    chosen: Dict[str, Path] = {}
    for base in roots.unit_dirs:
        try:
            names = [item for item in (base / unit_dir).iterdir() if item.name.endswith(".conf")]
        except OSError:
            continue
        for item in names:
            chosen.setdefault(item.name, item)
    return [chosen[name] for name in sorted(chosen)]


def _apply_dropin(text: str, policy: str, allow: List[str]) -> str:
    section = ""
    pending = ""
    for raw in text.splitlines():
        line = pending + raw.strip()
        pending = ""
        if line.endswith("\\"):
            pending = line[:-1] + " "
            continue
        if not line or line[0] in "#;":
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section != "Slice":
            continue
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key, value = key.strip(), value.strip()
        if key == "DevicePolicy":
            policy = value.lower() or "auto"
        elif key == "DeviceAllow":
            if not value:
                allow.clear()
                continue
            parts = value.split()
            permissions = parts[1] if len(parts) > 1 else "rwm"
            # CUDA opens device nodes read-write.
            if "r" in permissions and "w" in permissions:
                allow.append(parts[0])
    return policy


def _covers_all_gpus(pattern: str) -> bool:
    if pattern.startswith("char-"):
        wanted = pattern[len("char-") :]
        return any(fnmatch.fnmatchcase(name, wanted) for name in NVIDIA_CHAR_NAMES)
    return False


def _allows_minor(patterns: Sequence[str], minor: int) -> bool:
    node = f"/dev/nvidia{minor}"
    return any(
        not pattern.startswith("char-") and fnmatch.fnmatchcase(node, pattern)
        for pattern in patterns
    )


@dataclass(frozen=True)
class GpuAllowance:
    """The GPU indices one user may book under the administrators' device policy."""

    allowed: Tuple[int, ...]
    sources: Tuple[str, ...]
    note: str = ""

    def describe(self) -> str:
        return ",".join(map(str, self.allowed)) or "none"


def gpu_allowance(config: Config, uid: int) -> Optional[GpuAllowance]:
    """Return the user's allowed GPU indices, or None when the user is unrestricted."""
    roots = roots_for(config)
    policy = read_device_policy(uid, roots)
    if not policy.closed:
        return None
    if policy.all_gpus:
        return GpuAllowance(tuple(range(config.gpu_count)), policy.sources)
    devices = read_proc_devices(roots)
    note = ""
    if len(devices) == config.gpu_count:
        minor_to_index = {item.minor: item.index for item in devices}
    else:
        minor_to_index = {minor: minor for minor in range(config.gpu_count)}
        note = (
            "device minors taken as GPU indices: "
            f"{len(devices)} NVIDIA proc entries for {config.gpu_count} configured GPUs"
        )
    allowed = sorted(
        index
        for minor, index in minor_to_index.items()
        if _allows_minor(policy.patterns, minor)
    )
    return GpuAllowance(tuple(allowed), policy.sources, note)


def config_for_uid(config: Config, uid: int) -> Config:
    """Return ``config`` with the GPUs this user may not use added to ``disabled_gpus``."""
    allowance = gpu_allowance(config, uid)
    if allowance is None:
        return config
    blocked = set(config.disabled_gpus) | (set(range(config.gpu_count)) - set(allowance.allowed))
    return dataclasses.replace(config, disabled_gpus=tuple(sorted(blocked)))


def require_gpus_allowed(
    config: Config,
    uid: int,
    preferred: Optional[Sequence[int]],
    count: Optional[int],
) -> None:
    """Raise a BookingError naming the allowed GPUs when the request leaves them."""
    allowance = gpu_allowance(config, uid)
    if allowance is None:
        return
    allowed = set(allowance.allowed) - set(config.disabled_gpus)
    listing = ",".join(map(str, sorted(allowed))) or "none"
    outside = sorted({int(gpu) for gpu in preferred or ()} - allowed)
    if outside:
        raise BookingError(
            f"GPU {','.join(map(str, outside))} is not allowed for your account; "
            f"the administrators allow GPU {listing}"
        )
    if preferred is None and count is not None and count > len(allowed):
        raise BookingError(
            f"requested {count} GPU(s), but the administrators allow your account "
            f"only GPU {listing}"
        )


def launch_device_tokens(
    config: Config,
    selected_gpus: Sequence[int],
    devices: Sequence[GpuSnapshot],
) -> Tuple[str, ...]:
    """Return CUDA_VISIBLE_DEVICES tokens for physical GPU indices.

    The /proc table is preferred over the caller's NVML snapshot: inside a
    restricted slice NVML renumbers visible GPUs from 0, so an NVML index is not
    the physical index. NVML is used only when /proc does not know every GPU.
    A bare index is the last resort, when no UUID is obtainable.
    """
    # A simulated host has no driver; its snapshot is the only identity.
    simulated = bool(os.environ.get("BK_GPU_SIM_FILE"))
    by_index = (
        {}
        if simulated
        else {item.index: item.uuid for item in read_proc_devices(roots_for(config))}
    )
    indices = tuple(int(item) for item in selected_gpus)
    if indices and all(re.fullmatch(r"GPU-[0-9A-Za-z-]+", by_index.get(i, "")) for i in indices):
        return tuple(by_index[i] for i in indices)
    return cuda_visible_device_tokens(indices, devices)
