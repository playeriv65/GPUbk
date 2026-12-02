from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from .config import Config
from .device_identity import cached_device_names, quiet_last_samples
from .gpu import (
    UNKNOWN_DEVICE_NAME,
    GpuSnapshot,
    device_model_name,
    has_process_telemetry,
    has_process_utilization,
    has_stable_device_identifier,
    snapshot,
)
from .monitor import UsageAuditStore
from .quiet import current_quiet_gpus
from .timeparse import to_iso, utc_now
from .usage import (
    GPU_LIVE_QUIET,
    GpuLiveState,
    HistoricalGpuLoad,
    assess_gpu_live_states,
    combined_gpu_scores,
    gpu_selection_order,
    historical_gpu_loads,
)


@dataclass(frozen=True)
class GpuAdvice:
    generated_at: datetime
    snapshots: Sequence[GpuSnapshot]
    live_states: Dict[int, GpuLiveState]
    historical_loads: Dict[int, HistoricalGpuLoad]
    scores: Dict[int, float]
    order: List[int]
    device_names: Dict[int, str] = field(default_factory=dict)
    quiet_last_samples: Dict[int, Optional[datetime]] = field(default_factory=dict)

    @property
    def memory_capacities_mb(self) -> Dict[int, int]:
        return {
            item.index: item.memory_total_mb
            for item in self.snapshots
            if item.memory_total_mb > 0
        }

    def as_dict(self) -> dict:
        snapshots = {item.index: item for item in self.snapshots}
        return {
            "generated_at": to_iso(self.generated_at),
            "order": list(self.order),
            "gpus": [
                _gpu_advice_dict(
                    index,
                    snapshots.get(index),
                    self.live_states[index],
                    self.historical_loads[index],
                    self.scores[index],
                    self.device_names.get(index),
                    self.quiet_last_samples,
                )
                for index in sorted(self.live_states)
            ],
        }


def build_gpu_advice(
    config: Config,
    *,
    snapshots: Optional[Sequence[GpuSnapshot]] = None,
    history: Optional[dict] = None,
    at: Optional[datetime] = None,
) -> GpuAdvice:
    generated_at = at or utc_now()
    if snapshots is None:
        quiet = current_quiet_gpus(config, generated_at)
        devices = list(snapshot(config, skip=quiet) if quiet else snapshot(config))
    else:
        devices = list(snapshots)
    if history is None:
        history = UsageAuditStore(
            config.data_dir,
            config.lock_timeout_seconds,
            config.file_mode,
            config.dir_mode,
            config.storage_gid,
        ).load_load_history()
    live = assess_gpu_live_states(devices, config.gpu_count)
    quiet_samples = (
        quiet_last_samples(config, generated_at)
        if any(item.status == GPU_LIVE_QUIET for item in live.values())
        else {}
    )
    historical = historical_gpu_loads(
        history,
        config.gpu_count,
        generated_at,
        window_minutes=config.usage_load_window_minutes,
    )
    scores = combined_gpu_scores(live, historical)
    return GpuAdvice(
        generated_at=generated_at,
        snapshots=devices,
        live_states=live,
        historical_loads=historical,
        scores=scores,
        order=gpu_selection_order(live, scores),
        device_names=cached_device_names(config, generated_at),
        quiet_last_samples=quiet_samples,
    )


def _gpu_advice_dict(
    index: int,
    snapshot_item: Optional[GpuSnapshot],
    live: GpuLiveState,
    historical: HistoricalGpuLoad,
    score: float,
    cached_name: Optional[str] = None,
    quiet_samples: Optional[Dict[int, Optional[datetime]]] = None,
) -> dict:
    total = snapshot_item.memory_total_mb if snapshot_item is not None else 0
    used = snapshot_item.memory_used_mb if snapshot_item is not None else 0
    memory_known = total > 0
    live_dict = {
        "status": live.status,
        "reason": live.reason,
        "utilization_percent": live.utilization_percent,
        "memory_percent": round(live.memory_percent, 3),
        "process_count": live.process_count,
    }
    if live.status == GPU_LIVE_QUIET:
        # Not sampled during the reservation: never report idle or busy.
        last = (quiet_samples or {}).get(index)
        live_dict["last_sample_at"] = to_iso(last) if last is not None else None
    return {
        "index": index,
        "name": cached_name
        or device_model_name(snapshot_item)
        or UNKNOWN_DEVICE_NAME,
        "temperature_c": snapshot_item.temperature_c if snapshot_item is not None else None,
        "score": score,
        "live": live_dict,
        "history": {
            "predicted_percent": round(historical.predicted_percent, 3),
            "average_utilization_percent": round(historical.average_utilization_percent, 3),
            "busy_fraction": round(historical.busy_fraction, 4),
            "memory_percent": round(historical.memory_percent, 3),
            "sample_count": historical.sample_count,
        },
        "memory": {
            "used_mb": used if memory_known else None,
            "total_mb": total if memory_known else None,
            "free_mb": max(0, total - used) if memory_known else None,
        },
        "source": snapshot_item.source if snapshot_item is not None else "none",
        "capabilities": {
            "stable_device_identifier": bool(
                snapshot_item is not None
                and has_stable_device_identifier(snapshot_item)
            ),
            "process_telemetry": bool(
                snapshot_item is not None and has_process_telemetry(snapshot_item)
            ),
            "process_utilization": bool(
                snapshot_item is not None and has_process_utilization(snapshot_item)
            ),
        },
    }
