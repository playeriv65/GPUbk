"""Current GPU occupancy episodes, decided in one place: the monitor.

After every sample the monitor feeds the per-process classification it already computed
(``usage.classify_process_usage``) plus the ledger at the sample time into
:func:`advance_occupancy`. The result is persisted as ``usage/occupancy.json`` and read by
every consumer (``bk usage now``, the Gantt chart, chat bots). Nothing else derives "who runs
without a booking" or "which booking is idle".

Two kinds of episode, one per (GPU, user):

``unbooked``
    The user has at least one process on the GPU with a violation status (``unreserved`` or
    ``wrong-gpu``). ``since`` is the first sample in which that held without interruption.
``idle``
    A reservation of the user covers the GPU now and the user has no process there. ``since`` is
    the later of the reservation start and the last sample in which the user had a process on the
    GPU (or the start of tracking when neither is known).

An episode keeps its ``episode_id`` for as long as it lasts; a new one gets a new id. Finished
episodes stay in ``ended`` for ``ENDED_KEEP`` with an ``end_reason``.

Continuity: the previous document continues only when it was written at most
``CONTINUITY_INTERVALS`` sample intervals before the new sample. Otherwise (monitor was down)
open episodes are closed with reason ``monitor-gap`` and tracking starts fresh: ``since`` is then
the new sample time (or the reservation start for idle, if later).

A GPU whose process list is unknown (telemetry gap, unattributable process) keeps its previous
episodes unchanged and starts none: unknown occupancy is not absence.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .timeparse import parse_iso, to_iso
from .usage import USAGE_SYSTEM, USAGE_UNKNOWN, ProcessUsage, current_reservations

OCCUPANCY_VERSION = 1
KIND_UNBOOKED = "unbooked"
KIND_IDLE = "idle"
CONTINUITY_INTERVALS = 3
ENDED_KEEP = timedelta(hours=24)
ENDED_MAX = 500

END_USED_AGAIN = "used_again"
END_RELEASED = "released"
END_EXPIRED = "expired"
END_STOPPED = "stopped"
END_BOOKED = "booked"
END_MONITOR_GAP = "monitor-gap"


def empty_occupancy() -> dict:
    return {
        "version": OCCUPANCY_VERSION,
        "sampled_at": None,
        "tracking_since": None,
        "interval_seconds": None,
        "episodes": [],
        "ended": [],
        "last_seen": {},
    }


def advance_occupancy(
    previous: Optional[Mapping],
    usage_by_gpu: Mapping[int, Sequence[ProcessUsage]],
    reservations: Sequence[dict],
    at: datetime,
    *,
    interval_seconds: float,
    unobserved_gpus: frozenset = frozenset(),
) -> dict:
    """Return the occupancy document for the sample at ``at``.

    ``reservations`` is the full ledger list (cancelled ones are needed for end reasons);
    ``unobserved_gpus`` are GPUs whose process list cannot be trusted in this sample.
    """
    previous = dict(previous) if _valid(previous) else empty_occupancy()
    ended: List[dict] = [dict(item) for item in previous["ended"]]
    prior = {(e["kind"], e["gpu"], e["uid"]): dict(e) for e in previous["episodes"]}
    last_seen: Dict[str, str] = dict(previous["last_seen"])
    tracking_since = previous["tracking_since"]

    if not _continues(previous, at, interval_seconds):
        for episode in prior.values():
            ended.append(_finish(episode, previous["sampled_at"] or to_iso(at), END_MONITOR_GAP))
        prior, last_seen, tracking_since = {}, {}, to_iso(at)

    current = current_reservations(reservations, at)
    running: Dict[Tuple[int, int], str] = {}  # (gpu, uid) -> username, any non-system process
    violating: Dict[Tuple[int, int], str] = {}
    authorized: set = set()
    unknown_gpus = set(unobserved_gpus)
    for gpu, rows in usage_by_gpu.items():
        for row in rows:
            process = row.process
            if row.status == USAGE_SYSTEM:
                continue
            if row.status == USAGE_UNKNOWN or process.uid is None:
                unknown_gpus.add(gpu)
                continue
            key = (gpu, int(process.uid))
            running[key] = process.username
            if row.violation:
                violating[key] = process.username
            else:
                authorized.add(key)

    episodes: Dict[Tuple[str, int, int], dict] = {}
    # Unbooked episodes.
    for (gpu, uid), username in violating.items():
        key = (KIND_UNBOOKED, gpu, uid)
        episodes[key] = _continue(prior.get(key), at) or _new(KIND_UNBOOKED, gpu, uid, username, at, at)
    for key, episode in prior.items():
        if key[0] != KIND_UNBOOKED or key in episodes:
            continue
        if key[1] in unobserved_gpus:
            episodes[key] = episode
        else:
            reason = END_BOOKED if (key[1], key[2]) in authorized else END_STOPPED
            ended.append(_finish(episode, to_iso(at), reason))

    # Idle episodes: one per (GPU, holder).
    holders: Dict[Tuple[int, int], dict] = {}
    for reservation in current:
        uid = int(reservation.get("uid", -1))
        for gpu in reservation.get("gpus", []):
            held = holders.get((int(gpu), uid))
            if held is None or reservation["start_at"] < held["start_at"]:
                holders[(int(gpu), uid)] = reservation
    for key, username in running.items():
        last_seen[f"{key[0]}:{key[1]}"] = to_iso(at)
    for (gpu, uid), reservation in holders.items():
        key = (KIND_IDLE, gpu, uid)
        old = prior.get(key)
        if gpu in unknown_gpus:
            if old is not None:
                episodes[key] = _with_reservation(old, reservation)
            continue
        if (gpu, uid) in running:
            if old is not None:
                ended.append(_finish(old, to_iso(at), END_USED_AGAIN))
            continue
        if old is not None:
            episodes[key] = _with_reservation(_continue(old, at), reservation)
            continue
        floor = last_seen.get(f"{gpu}:{uid}") or tracking_since or to_iso(at)
        since = max(parse_iso(reservation["start_at"]), parse_iso(floor), key=lambda t: t)
        since = min(since, at)
        episode = _new(KIND_IDLE, gpu, uid, str(reservation.get("username", uid)), since, at)
        episodes[key] = _with_reservation(episode, reservation)
    by_id = {str(item.get("id")): item for item in reservations}
    for key, episode in prior.items():
        if key[0] != KIND_IDLE or key in episodes or (key[1], key[2]) in holders:
            continue
        ended.append(_finish_idle_reservation(episode, by_id.get(str(episode.get("reservation_id"))), at))

    keep = {f"{g}:{u}" for (g, u) in holders} | {f"{g}:{u}" for (g, u) in running}
    last_seen = {k: v for k, v in last_seen.items() if k in keep}
    cutoff = at - ENDED_KEEP
    ended = [item for item in ended if parse_iso(item["ended_at"]) >= cutoff][-ENDED_MAX:]
    return {
        "version": OCCUPANCY_VERSION,
        "sampled_at": to_iso(at),
        "tracking_since": tracking_since or to_iso(at),
        "interval_seconds": interval_seconds,
        "episodes": sorted(episodes.values(), key=lambda e: (e["gpu"], e["kind"], e["username"])),
        "ended": ended,
        "last_seen": last_seen,
    }


def _valid(document: Optional[Mapping]) -> bool:
    return (
        isinstance(document, Mapping)
        and document.get("version") == OCCUPANCY_VERSION
        and isinstance(document.get("episodes"), list)
        and isinstance(document.get("ended"), list)
        and isinstance(document.get("last_seen"), dict)
    )


def _continues(previous: Mapping, at: datetime, interval_seconds: float) -> bool:
    if not previous["sampled_at"]:
        return False
    gap = (at - parse_iso(previous["sampled_at"])).total_seconds()
    return 0 <= gap <= CONTINUITY_INTERVALS * interval_seconds


def _new(kind: str, gpu: int, uid: int, username: str, since: datetime, at: datetime) -> dict:
    return {
        "episode_id": uuid.uuid4().hex,
        "kind": kind,
        "gpu": gpu,
        "uid": uid,
        "username": username,
        "since": to_iso(since),
        "last_sample_at": to_iso(at),
        "reservation_id": None,
    }


def _continue(episode: Optional[dict], at: datetime) -> Optional[dict]:
    if episode is None:
        return None
    return {**episode, "last_sample_at": to_iso(at)}


def _with_reservation(episode: dict, reservation: Mapping) -> dict:
    return {
        **episode,
        "reservation_id": str(reservation.get("id", "")),
        "reservation_start_at": reservation["start_at"],
        "reservation_end_at": reservation["end_at"],
    }


def _finish(episode: dict, ended_at: str, reason: str) -> dict:
    return {**episode, "ended_at": ended_at, "end_reason": reason}


def _finish_idle_reservation(episode: dict, reservation: Optional[Mapping], at: datetime) -> dict:
    """The holder's reservation no longer covers the GPU: cancelled (released) or ended."""
    ended_at = at
    reason = END_EXPIRED
    if reservation is not None:
        if reservation.get("status") == "cancelled":
            reason = END_RELEASED
            cancelled = (reservation.get("cancel_operation") or {}).get("at") or reservation.get("updated_at")
            if cancelled:
                ended_at = min(at, parse_iso(cancelled))
        else:
            ended_at = min(at, parse_iso(str(reservation["end_at"])))
    return _finish(episode, to_iso(max(ended_at, parse_iso(episode["since"]))), reason)
