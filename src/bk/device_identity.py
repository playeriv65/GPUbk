# SPDX-License-Identifier: Apache-2.0
"""Stable device identity (UUID and model name) read from the monitor's cache.

Selection by model and Bash visibility must keep working while the monitor
suspends driver sampling, so neither may query NVML or nvidia-smi. Both read the
identity the monitor persisted in ``usage/collector.json``.
"""

from __future__ import annotations

import json
import os
import stat
from datetime import datetime
from typing import Dict, Optional

from .collector_status import classify_collector_document
from .config import Config
from .fileio import open_existing_regular
from .gpu import GpuSnapshot, device_model_name, snapshot
from .models import BookingError
from .timeparse import parse_iso, utc_now

MAX_COLLECTOR_BYTES = 1024 * 1024


def _load_collector(config: Config, current: datetime) -> dict:
    path = config.data_dir / "usage" / "collector.json"
    fd = open_existing_regular(path)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        metadata = os.fstat(stream.fileno())
        owner = (
            config.monitor_uid
            if config.monitor_uid is not None
            else config.broker_uid
            if config.broker_uid is not None
            else config.config_owner_uid
            if config.config_owner_uid is not None
            else os.getuid()
        )
        if metadata.st_uid != owner or stat.S_IMODE(metadata.st_mode) & 0o022:
            raise BookingError(
                "collector snapshot is not owned by the configured monitor or is writable by others"
            )
        raw = stream.read(MAX_COLLECTOR_BYTES + 1)
    if len(raw) > MAX_COLLECTOR_BYTES:
        raise BookingError("collector snapshot exceeds its size limit")
    collector = classify_collector_document(
        json.loads(raw), now=current, expected_gpu_count=config.gpu_count
    )
    if collector.get("fresh") is not True:
        raise BookingError(
            f"device identity snapshot is unavailable: {collector['state']}"
        )
    return collector


def load_cached_devices(
    config: Config, now: Optional[datetime] = None
) -> Dict[int, GpuSnapshot]:
    """Return per-index identity from the fresh collector snapshot.

    Raises BookingError when the snapshot is missing, unsafe, stale or invalid.
    Devices without a trusted UUID carry an empty ``device_uuid``; devices with an
    unknown model carry the unknown placeholder name.
    """
    current = now or utc_now()
    if os.environ.get("BK_GPU_SIM_FILE") and config.broker_socket is None:
        return {
            item.index: item
            for item in snapshot(config)
            if item.source == "simulation"
        }
    collector = _load_collector(config, current)
    devices = {}
    for item in collector["devices"]:
        if not (item.get("device_telemetry") is True or item.get("identity_only") is True):
            continue
        trusted = item.get("stable_device_identifier") is True
        devices[item["gpu"]] = GpuSnapshot(
            index=item["gpu"],
            name=item.get("device_name", ""),
            device_uuid=item.get("device_uuid", "") if trusted else "",
            source="identity-cache",
        )
    return devices


def quiet_last_samples(
    config: Config, now: Optional[datetime] = None
) -> Dict[int, Optional[datetime]]:
    """Time of the latest sparse check for each GPU in a quiet window.

    A GPU maps to None when the monitor has not sampled it yet. Unreadable
    collector status yields no entries.
    """
    try:
        collector = _load_collector(config, now or utc_now())
    except (BookingError, OSError, ValueError, TypeError, KeyError):
        return {}
    return {
        int(item["gpu"]): (
            parse_iso(item["last_sampled_at"]) if item.get("last_sampled_at") else None
        )
        for item in collector["devices"]
        if item.get("quiet") is True
    }


def cached_device_names(
    config: Config, now: Optional[datetime] = None
) -> Dict[int, str]:
    """Return known model names by GPU index; unreadable identity yields no names."""
    try:
        devices = load_cached_devices(config, now)
    except (BookingError, OSError, ValueError, TypeError, KeyError):
        return {}
    return {
        index: name
        for index, device in devices.items()
        if (name := device_model_name(device))
    }
