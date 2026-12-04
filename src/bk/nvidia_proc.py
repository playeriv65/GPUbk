# SPDX-License-Identifier: Apache-2.0
"""The NVIDIA driver's proc table: physical GPU index, device minor, UUID, bus id.

``/proc/driver/nvidia/gpus/<bus id>/information`` is readable by everyone and is
not filtered by cgroups, so it lists every GPU even inside a systemd slice whose
device policy lets the process open only some of them. Sorted by bus id it gives
the GPUBK index (the order of nvidia-smi and CUDA_DEVICE_ORDER=PCI_BUS_ID).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from .config import Config, GpuAccessRoots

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
