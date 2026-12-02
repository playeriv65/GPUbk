"""Quiet reservations: GPUs that are not sampled, and the sparse checks they get.

A reservation made with ``--quiet`` is a protected timing window. The monitor
does not query its GPUs except at the reservation start, every
``quiet_sample_interval_seconds`` and once in the last
``quiet_final_sample_lead_seconds`` before it ends. Only those GPUs are skipped;
every other GPU is sampled on the normal cadence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence

from .config import Config
from .gpu import GpuSnapshot, snapshot
from .models import STATUS_ACTIVE, BookingError
from .storage import LedgerStore
from .timeparse import parse_iso, utc_now

SAMPLE_REASON_START = "start"
SAMPLE_REASON_INTERVAL = "interval"
SAMPLE_REASON_FINAL = "final"


def quiet_reservations(reservations: Iterable[dict], now: datetime) -> List[dict]:
    """Return active quiet reservations whose window contains ``now``."""
    return [
        item
        for item in reservations
        if item.get("quiet") is True
        and item.get("status") == STATUS_ACTIVE
        and parse_iso(item["start_at"]) <= now < parse_iso(item["end_at"])
    ]


@dataclass(frozen=True)
class QuietPlan:
    """What one monitor round must do for quiet reservations."""

    protected: FrozenSet[int]
    unsampled: FrozenSet[str]
    due: Dict[str, str]


class QuietSampleSchedule:
    """Decide when each quiet reservation is due for a sparse check.

    The state is in memory. After a monitor restart every active quiet
    reservation is due once, exactly like a reservation that just started.
    """

    def __init__(self, interval_seconds: int, final_lead_seconds: int):
        self.interval = timedelta(seconds=interval_seconds)
        self.final_lead = timedelta(seconds=final_lead_seconds)
        self._last: Dict[str, datetime] = {}
        self._final_done: set[str] = set()

    def plan(self, reservations: Sequence[dict], now: datetime) -> QuietPlan:
        quiet = quiet_reservations(reservations, now)
        due: Dict[str, str] = {}
        for item in quiet:
            identifier = str(item["id"])
            last = self._last.get(identifier)
            if last is None:
                due[identifier] = SAMPLE_REASON_START
            elif now - last >= self.interval:
                due[identifier] = SAMPLE_REASON_INTERVAL
            elif (
                identifier not in self._final_done
                and now >= parse_iso(item["end_at"]) - self.final_lead
            ):
                due[identifier] = SAMPLE_REASON_FINAL
        due_gpus = {gpu for item in quiet if str(item["id"]) in due for gpu in item["gpus"]}
        quiet_gpus = {gpu for item in quiet for gpu in item["gpus"]}
        return QuietPlan(
            protected=frozenset(quiet_gpus - due_gpus),
            unsampled=frozenset(
                str(item["id"]) for item in quiet if str(item["id"]) not in due
            ),
            due=due,
        )

    def commit(self, plan: QuietPlan, reservations: Sequence[dict], now: datetime) -> None:
        """Record that the due reservations were sampled at ``now``."""
        by_id = {str(item["id"]): item for item in reservations}
        for identifier in plan.due:
            self._last[identifier] = now
            if now >= parse_iso(by_id[identifier]["end_at"]) - self.final_lead:
                self._final_done.add(identifier)
        live = {str(item["id"]) for item in quiet_reservations(reservations, now)}
        for identifier in set(self._last) - live:
            self._last.pop(identifier, None)
            self._final_done.discard(identifier)

    def last_sample_by_gpu(
        self, reservations: Sequence[dict], now: datetime
    ) -> Dict[int, datetime]:
        """Latest sparse-check time for every GPU of an active quiet reservation."""
        result: Dict[int, datetime] = {}
        for item in quiet_reservations(reservations, now):
            last = self._last.get(str(item["id"]))
            if last is None:
                continue
            for gpu in item["gpus"]:
                if gpu not in result or last > result[gpu]:
                    result[int(gpu)] = last
        return result


def active_quiet_gpus(ledger: dict, now: datetime) -> FrozenSet[int]:
    return frozenset(
        int(gpu)
        for item in quiet_reservations(ledger.get("reservations", []), now)
        for gpu in item["gpus"]
    )


def current_quiet_gpus(config: Config, now: Optional[datetime] = None) -> FrozenSet[int]:
    """GPUs under an active quiet reservation, read from the committed ledger.

    A missing or unreadable ledger means no quiet reservation is known.
    """
    store = LedgerStore(
        config.data_dir,
        config.lock_timeout_seconds,
        config.backup_keep,
        config.file_mode,
        config.dir_mode,
        config.storage_gid,
    )
    try:
        ledger = store.load_read_only()
    except (OSError, ValueError, BookingError):
        return frozenset()
    return active_quiet_gpus(ledger, now or utc_now())


def snapshot_outside_quiet(
    config: Config, now: Optional[datetime] = None
) -> List[GpuSnapshot]:
    """Client-side sample that never queries the GPUs of an active quiet reservation."""
    quiet = current_quiet_gpus(config, now)
    return snapshot(config, skip=quiet) if quiet else snapshot(config)
