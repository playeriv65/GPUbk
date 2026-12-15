"""Share and exclusive requests between users of the same GPUs.

A GPU is held, at any time, either by one exclusive reservation or by any
number of shared reservations; all sharers are peers. Two writes need the
consent of other users and are therefore stored as requests in
``ledger["share_requests"]`` until every required user has accepted:

* ``share``: book shared on a GPU that an exclusive reservation holds. On
  acceptance every exclusive holder becomes shared on those GPUs and the
  requester's shared reservation is created.
* ``exclusive``: switch one's own shared reservation to exclusive while other
  users hold overlapping shared reservations. On acceptance their overlapping
  portions are released and the requester's reservation becomes exclusive.

Requests are applied inside the broker's ledger transaction. Applying
revalidates against the ledger at that moment and marks the request ``void``
instead of applying when the ledger no longer matches what was consented to.
"""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from .config import Config
from .gpu_access import config_for_uid
from .host_resources import host_budget_conflict
from .granularity import ceil_to_slot, floor_to_slot
from .models import (
    JOB_CANCELLED,
    JOB_CLAIMED,
    JOB_PENDING,
    JOB_RUNNING,
    MODE_EXCLUSIVE,
    MODE_SHARED,
    REQUEST_ACCEPTED,
    REQUEST_CANCELLED,
    REQUEST_DECLINED,
    REQUEST_EXCLUSIVE,
    REQUEST_EXPIRED,
    REQUEST_PENDING,
    REQUEST_SHARE,
    REQUEST_VOID,
    STATUS_ACTIVE,
    STATUS_CANCELLED,
    Actor,
    BookingError,
    BookingRequest,
    BookingResult,
    EditRequest,
)
from .schedule_index import ReservationIndex
from .scheduler import (
    _append_edit_history,
    _availability_detail_indexed,
    _find_reservation,
    _log_item,
    _operation_signature,
    _overlaps,
    _reservation_edit_state,
    booking_policy_conflict,
    exclusive_holders_on_gpu,
    maintained_transaction,
)
from .storage import LedgerStore
from .timeparse import format_local, format_local_range, parse_iso, to_iso, utc_now


RELEASED_CANCEL_KIND = "released"
MAX_PENDING_REQUESTS_PER_USER = 32
_TERMINAL = (
    REQUEST_ACCEPTED,
    REQUEST_DECLINED,
    REQUEST_EXPIRED,
    REQUEST_CANCELLED,
    REQUEST_VOID,
)


class _Void(Exception):
    """The ledger no longer matches what the request was consented to."""


# --------------------------------------------------------------------------
# Views and lookups


def effective_status(request: dict, now: datetime) -> str:
    """Status as of ``now``; a pending request past its expiry reads as expired."""
    status = str(request.get("status"))
    if status == REQUEST_PENDING and parse_iso(request["expires_at"]) <= now:
        return REQUEST_EXPIRED
    return status


def public_request(request: dict, uid: int, now: Optional[datetime] = None) -> dict:
    """The JSON view of a request, from the point of view of user ``uid``."""
    now = now or utc_now()
    status = effective_status(request, now)
    consented = {int(item["uid"]) for item in request.get("consents", [])}
    required = [dict(item) for item in request.get("required_consenters", [])]
    waiting = [
        {"uid": int(item["uid"]), "username": item["username"]}
        for item in required
        if int(item["uid"]) not in consented
    ]
    incoming = any(int(item["uid"]) == uid for item in required)
    return {
        "id": request["id"],
        "short_id": str(request["id"])[:8],
        "kind": request["kind"],
        "status": status,
        "requester": {
            "uid": int(request["requester_uid"]),
            "username": request["requester_username"],
        },
        "mine": int(request["requester_uid"]) == uid,
        "incoming": incoming,
        "my_response": (
            ("accepted" if uid in consented else "pending") if incoming else None
        ),
        "gpus": list(request["gpus"]),
        "start_at": request["start_at"],
        "end_at": request["end_at"],
        "target_reservation_ids": list(request["target_reservation_ids"]),
        "required_consenters": [
            {"uid": int(item["uid"]), "username": item["username"]}
            for item in required
        ],
        "consents": [dict(item) for item in request.get("consents", [])],
        "waiting_on": waiting if status == REQUEST_PENDING else [],
        "created_at": request["created_at"],
        "expires_at": request["expires_at"],
        "decided_at": request.get("decided_at"),
        "reason": request.get("reason"),
        "result_reservation_ids": list(request.get("result_reservation_ids", [])),
    }


def list_requests(
    ledger: dict, uid: int, *, now: Optional[datetime] = None, include_closed: bool = False
) -> dict:
    """Requests waiting on ``uid`` (incoming) and made by ``uid`` (outgoing)."""
    now = now or utc_now()
    incoming: List[dict] = []
    outgoing: List[dict] = []
    for request in ledger.get("share_requests", []):
        view = public_request(request, uid, now)
        open_request = view["status"] == REQUEST_PENDING
        if view["incoming"] and (
            include_closed or (open_request and view["my_response"] == "pending")
        ):
            incoming.append(view)
        if view["mine"] and (include_closed or open_request):
            outgoing.append(view)
    key = lambda item: (item["created_at"], item["id"])  # noqa: E731
    return {"incoming": sorted(incoming, key=key), "outgoing": sorted(outgoing, key=key)}


def pending_incoming(ledger: dict, uid: int, now: Optional[datetime] = None) -> List[dict]:
    return list_requests(ledger, uid, now=now)["incoming"]


def request_summary(view: dict) -> str:
    """One text line describing a request view (see ``public_request``)."""
    gpus = ",".join(str(gpu) for gpu in view["gpus"])
    span = format_local_range(view["start_at"], view["end_at"])
    waiting = ", ".join(item["username"] for item in view["waiting_on"]) or "-"
    kind = "share" if view["kind"] == REQUEST_SHARE else "exclusive"
    if view["incoming"] and view["status"] == "pending" and view["my_response"] == "pending":
        wants = f"to share GPU {gpus}" if view["kind"] == REQUEST_SHARE else f"to use GPU {gpus} alone"
        return (
            f"request {view['short_id']}: {view['requester']['username']} asks "
            f"{wants} {span}; `bk accept {view['short_id']}` or "
            f"`bk decline {view['short_id']}` (expires {format_local(view['expires_at'])})"
        )
    return (
        f"request {view['short_id']} {kind} GPU {gpus} {span} "
        f"{view['status']}; waiting on {waiting}"
    )


def pending_request_lines(ledger: dict, uid: int, now: Optional[datetime] = None) -> List[str]:
    """Text lines for pending requests that wait on ``uid``."""
    return [request_summary(view) for view in pending_incoming(ledger, uid, now)]


def pending_job_spec_ids(ledger: dict, uid: Optional[int] = None) -> Dict[str, int]:
    """Private job specs (spec ID to requester UID) that pending requests will use.

    A request carrying a scheduled command keeps its spec until it is applied;
    once it closes unapplied the spec is no longer referenced.
    """
    found: Dict[str, int] = {}
    for request in ledger.get("share_requests", []):
        if request.get("status") != REQUEST_PENDING:
            continue
        job = request.get("reservation", {}).get("job")
        if not isinstance(job, dict) or not job.get("spec_id"):
            continue
        requester = int(request["requester_uid"])
        if uid is None or requester == uid:
            found[str(job["spec_id"])] = requester
    return found


def find_request_replay(
    ledger: dict, uid: int, op_id: str, signature: str
) -> Optional[dict]:
    """The request this operation ID already created, if any."""
    for request in ledger.get("share_requests", []):
        if int(request.get("requester_uid", -1)) != uid or request.get("op_id") != op_id:
            continue
        if request.get("operation_signature") != signature:
            raise BookingError("operation ID was already used for a different write")
        return copy.deepcopy(request)
    return None


def find_request(ledger: dict, request_id: str) -> Optional[dict]:
    """Look a request up by full ID or by a unique ID prefix."""
    exact = [r for r in ledger.get("share_requests", []) if r.get("id") == request_id]
    if exact:
        return exact[0]
    matches = [
        r
        for r in ledger.get("share_requests", [])
        if len(request_id) >= 4 and str(r.get("id", "")).startswith(request_id)
    ]
    if len(matches) > 1:
        raise BookingError(f"request ID prefix {request_id!r} is ambiguous")
    return matches[0] if matches else None


def maintain_requests(
    ledger: dict, now: datetime, retention_days: int
) -> Tuple[bool, List[dict]]:
    """Expire overdue pending requests and drop old closed ones.

    Returns whether the ledger changed and the audit entries for the expiries.
    """
    changed = False
    logs: List[dict] = []
    requests = ledger.setdefault("share_requests", [])
    for request in requests:
        if (
            request.get("status") == REQUEST_PENDING
            and parse_iso(request["expires_at"]) <= now
        ):
            request["status"] = REQUEST_EXPIRED
            request["decided_at"] = to_iso(now)
            request["reason"] = "not answered in time"
            logs.extend(
                _decision_logs(
                    Actor(int(request["requester_uid"]), request["requester_username"]),
                    request,
                    "request-expire",
                    request["reason"],
                )
            )
            changed = True
    if retention_days > 0:
        cutoff = now - timedelta(days=retention_days)
        retained = [
            item
            for item in requests
            if item.get("status") == REQUEST_PENDING
            or parse_iso(item.get("decided_at") or item["created_at"]) > cutoff
        ]
        if len(retained) != len(requests):
            ledger["share_requests"] = retained
            changed = True
    return changed, logs


# --------------------------------------------------------------------------
# Creating requests


def propose_share_request(
    ledger: dict,
    config: Config,
    request: BookingRequest,
    *,
    now: datetime,
    start: datetime,
    end: datetime,
    preferred: Optional[Sequence[int]],
    excluded: Sequence[int],
    gpu_order: Sequence[int],
    expected_memory_mb: Optional[int],
    memory_capacities: Dict[int, int],
    budget: dict,
    label: Optional[str],
    op_id: Optional[str],
    operation_signature: str,
    job_metadata: Optional[dict],
) -> Optional[Tuple[dict, List[dict]]]:
    """Turn an exact shared booking blocked by exclusive holders into a request.

    Returns ``None`` when no exclusive reservation is what blocks it, so the
    caller reports the ordinary failure.
    """
    actor = request.actor
    index = ReservationIndex.from_ledger(ledger, now)
    excluded_set = set(excluded)

    def holders(gpu: int):
        return exclusive_holders_on_gpu(index, gpu, start, end)

    if preferred is not None:
        gpus = list(preferred)
    else:
        direct: List[int] = []
        blocked: List[Tuple[int, int, int]] = []
        for rank, gpu in enumerate(gpu_order):
            if gpu in excluded_set or gpu in config.disabled_gpus:
                continue
            held_by = {int(item.record["uid"]) for item in holders(gpu)}
            if not held_by:
                ok, _reason = _availability_detail_indexed(
                    index,
                    gpu,
                    start,
                    end,
                    MODE_SHARED,
                    expected_memory_mb,
                    memory_capacities,
                    config.shared_memory_reserve_mb,
                )
                if ok:
                    direct.append(gpu)
            elif actor.uid not in held_by:
                blocked.append((len(held_by), rank, gpu))
        blocked.sort()
        gpus = sorted(
            [*direct, *(gpu for _holders, _rank, gpu in blocked)][: request.count]
        )
        if len(gpus) < request.count:
            return None

    targets: Dict[str, dict] = {}
    for gpu in gpus:
        held = holders(gpu)
        if not held:
            ok, reason = _availability_detail_indexed(
                index,
                gpu,
                start,
                end,
                MODE_SHARED,
                expected_memory_mb,
                memory_capacities,
                config.shared_memory_reserve_mb,
            )
            if not ok:
                raise BookingError(reason)
        for item in held:
            if int(item.record["uid"]) == actor.uid:
                raise BookingError(
                    f"you already hold GPU {gpu} exclusively during that time; "
                    "switch that reservation with `bk edit ID --shared`"
                )
            targets[str(item.record["id"])] = item.record
    if not targets:
        return None
    _require_no_duplicate(ledger, actor, REQUEST_SHARE, gpus, to_iso(start), to_iso(end))
    reservation: dict = {"mode": MODE_SHARED, **budget}
    if label is not None:
        reservation["label"] = label
    if expected_memory_mb is not None:
        reservation["expected_memory_mb"] = expected_memory_mb
    if job_metadata is not None:
        reservation["job"] = dict(job_metadata)
    for record in targets.values():
        _require_splittable(record, set(gpus), "share")
    return _store_request(
        ledger,
        config,
        actor,
        now,
        kind=REQUEST_SHARE,
        gpus=gpus,
        start=start,
        end=end,
        targets=list(targets.values()),
        reservation=reservation,
        op_id=op_id,
        operation_signature=operation_signature,
    )


def _propose_exclusive_request(
    ledger: dict,
    config: Config,
    actor: Actor,
    reservation: dict,
    gpus: List[int],
    others: List[dict],
    window: Tuple[datetime, datetime],
    now: datetime,
    op_id: Optional[str],
    operation_signature: str,
) -> Tuple[dict, List[dict]]:
    _require_no_duplicate(
        ledger, actor, REQUEST_EXCLUSIVE, gpus, to_iso(window[0]), to_iso(window[1])
    )
    for record in others:
        _require_splittable(record, set(gpus), "exclusive")
        _require_releasable(record, set(gpus), window)
    return _store_request(
        ledger,
        config,
        actor,
        now,
        kind=REQUEST_EXCLUSIVE,
        gpus=gpus,
        start=window[0],
        end=window[1],
        targets=others,
        reservation={"id": reservation["id"], "snapshot": _fingerprint(reservation)},
        op_id=op_id,
        operation_signature=operation_signature,
    )


def _store_request(
    ledger: dict,
    config: Config,
    actor: Actor,
    now: datetime,
    *,
    kind: str,
    gpus: Sequence[int],
    start: datetime,
    end: datetime,
    targets: Sequence[dict],
    reservation: dict,
    op_id: Optional[str],
    operation_signature: str,
) -> Tuple[dict, List[dict]]:
    open_count = sum(
        1
        for item in ledger.get("share_requests", [])
        if item.get("status") == REQUEST_PENDING
        and int(item.get("requester_uid", -1)) == actor.uid
    )
    if open_count >= MAX_PENDING_REQUESTS_PER_USER:
        raise BookingError(
            f"you already have {open_count} pending requests; cancel some first"
        )
    consenters: Dict[int, str] = {}
    for record in targets:
        consenters.setdefault(
            int(record["uid"]), str(record.get("username", record["uid"]))
        )
    stored = {
        "id": str(uuid.uuid4()),
        "kind": kind,
        "status": REQUEST_PENDING,
        "requester_uid": actor.uid,
        "requester_username": actor.username,
        "gpus": sorted(int(gpu) for gpu in gpus),
        "start_at": to_iso(start),
        "end_at": to_iso(end),
        "target_reservation_ids": [str(item["id"]) for item in targets],
        "required_consenters": [
            {"uid": uid, "username": name} for uid, name in sorted(consenters.items())
        ],
        "consents": [],
        "snapshot": {str(item["id"]): _fingerprint(item) for item in targets},
        "reservation": reservation,
        "created_at": to_iso(now),
        "expires_at": to_iso(now + timedelta(minutes=config.share_request_ttl_minutes)),
        "decided_at": None,
        "reason": None,
        "op_id": op_id,
        "operation_signature": operation_signature if op_id else None,
    }
    ledger.setdefault("share_requests", []).append(stored)
    logs = [_request_log(actor, "request-create", stored, "pending", "waiting for consent")]
    logs.extend(
        _request_log(
            Actor(uid, name), "request-incoming", stored, "pending", f"from {actor.username}"
        )
        for uid, name in sorted(consenters.items())
    )
    return copy.deepcopy(stored), logs


def _require_no_duplicate(
    ledger: dict, actor: Actor, kind: str, gpus: Sequence[int], start_at: str, end_at: str
) -> None:
    wanted = sorted(int(gpu) for gpu in gpus)
    now = utc_now()
    for item in ledger.get("share_requests", []):
        if (
            effective_status(item, now) == REQUEST_PENDING
            and int(item.get("requester_uid", -1)) == actor.uid
            and item.get("kind") == kind
            and sorted(item.get("gpus", [])) == wanted
            and item.get("start_at") == start_at
            and item.get("end_at") == end_at
        ):
            raise BookingError(
                f"an identical {kind} request is already pending "
                f"(id {str(item['id'])[:8]}); wait for it or cancel it"
            )


def _require_splittable(record: dict, gpus: set, what: str) -> None:
    if isinstance(record.get("job"), dict) and not set(record.get("gpus", [])) <= gpus:
        raise BookingError(
            f"reservation {str(record['id'])[:8]} carries a scheduled command on more "
            f"GPUs than this {what} request covers; request all of its GPUs "
            f"({','.join(map(str, sorted(record['gpus'])))}) or ask its owner to split it"
        )


# --------------------------------------------------------------------------
# Switching the mode of one's own reservation


def switch_mode(
    ledger: dict,
    config: Config,
    request: EditRequest,
    reservation: dict,
    new_mode: str,
    now: datetime,
    op_id: Optional[str],
    operation_signature: str,
    changed: bool,
):
    """Mutator body of ``edit_booking`` for a change of the reservation's mode."""
    actor = request.actor
    if op_id:
        replayed = find_request_replay(ledger, actor.uid, op_id, operation_signature)
        if replayed is not None:
            return (
                ledger,
                BookingResult(reservation, False, "operation already applied", request=replayed),
                [],
                changed,
            )
    other_changes = (
        request.start_at is not None
        or request.duration_seconds is not None
        or request.count is not None
        or request.excluded_gpus is not None
        or request.update_expected_memory
        or request.allow_queue
        or request.host_cpus is not None
        or request.host_memory_mb is not None
    )
    if other_changes:
        raise BookingError(
            "switching between shared and exclusive must be its own edit; "
            "change time, GPU count, memory or host budget separately"
        )
    owned = sorted(int(gpu) for gpu in reservation.get("gpus", []))
    subset = sorted(set(request.preferred_gpus)) if request.preferred_gpus else owned
    if not set(subset) <= set(owned):
        raise BookingError(
            f"GPU(s) {','.join(map(str, sorted(set(subset) - set(owned))))} "
            "are not part of this reservation"
        )
    _require_splittable(reservation, set(subset), "mode switch")
    before = _reservation_edit_state(reservation)

    if new_mode == MODE_SHARED:
        target, logs = _carve_gpus(ledger, reservation, set(subset), actor, now)
        target["mode"] = MODE_SHARED
        target.pop("exclusive_from", None)
        return _finish_switch(ledger, target, actor, now, op_id, operation_signature, before, logs, "now shared")

    window = _remaining_window(reservation, config, now)
    others = _overlapping_others(ledger, actor.uid, subset, window, reservation["id"], now)
    if others:
        pending, logs = _propose_exclusive_request(
            ledger,
            config,
            actor,
            reservation,
            subset,
            others,
            window,
            now,
            op_id,
            operation_signature,
        )
        return (
            ledger,
            BookingResult(reservation, False, "exclusive request pending", request=pending),
            logs,
            True,
        )
    target, logs = _carve_gpus(ledger, reservation, set(subset), actor, now)
    _make_exclusive(target, window[0])
    return _finish_switch(ledger, target, actor, now, op_id, operation_signature, before, logs, "now exclusive")


def _finish_switch(
    ledger: dict,
    target: dict,
    actor: Actor,
    now: datetime,
    op_id: Optional[str],
    operation_signature: str,
    before: dict,
    logs: List[dict],
    message: str,
):
    target["updated_at"] = to_iso(now)
    history_op_id = _append_edit_history(
        target, actor, now, op_id, operation_signature, before
    )
    logs.append(
        _log_item(actor, "edit", target, "ok", message, operation_id=history_op_id)
    )
    return ledger, BookingResult(target, True, "updated"), logs, True


def _make_exclusive(record: dict, since: datetime) -> None:
    """Switch to exclusive; others released for it run until ``since``.

    ``exclusive_from`` is recorded only when that is after the reservation's
    start, i.e. the switch happened while it was running.
    """
    record["mode"] = MODE_EXCLUSIVE
    if since > parse_iso(record["start_at"]):
        record["exclusive_from"] = to_iso(since)
    else:
        record.pop("exclusive_from", None)


def _remaining_window(
    reservation: dict, config: Config, now: datetime
) -> Tuple[datetime, datetime]:
    start = max(parse_iso(reservation["start_at"]), ceil_to_slot(now, config.slot_minutes))
    return start, parse_iso(reservation["end_at"])


def _overlapping_others(
    ledger: dict,
    uid: int,
    gpus: Sequence[int],
    window: Tuple[datetime, datetime],
    own_id: str,
    now: datetime,
) -> List[dict]:
    """Other users' shared reservations on ``gpus`` inside the window."""
    start, end = window
    if start >= end:
        return []
    found = []
    wanted = set(gpus)
    for record in ledger.get("reservations", []):
        if record.get("status") != STATUS_ACTIVE or record.get("id") == own_id:
            continue
        if not wanted & set(record.get("gpus", [])):
            continue
        if not _overlaps(start, end, parse_iso(record["start_at"]), parse_iso(record["end_at"])):
            continue
        if parse_iso(record["end_at"]) <= now:
            continue
        if int(record["uid"]) == uid:
            raise BookingError(
                f"another reservation of yours ({str(record['id'])[:8]}) overlaps "
                "those GPUs in that period; edit or cancel it first"
            )
        found.append(record)
    return found


# --------------------------------------------------------------------------
# Answering and cancelling requests


def respond_to_request(
    store: LedgerStore,
    config: Config,
    actor: Actor,
    request_id: str,
    *,
    accept: bool,
) -> dict:
    """Accept or decline a request as one of its required users."""
    broker = getattr(store, "broker_respond_request", None)
    if callable(broker):
        return broker(actor, request_id, accept)
    config = config_for_uid(config, actor.uid)

    def mutate(ledger: dict, now: datetime, changed: bool):
        request = find_request(ledger, request_id)
        if request is None:
            raise BookingError("request not found")
        short = str(request["id"])[:8]
        required = {int(item["uid"]) for item in request["required_consenters"]}
        if actor.uid not in required:
            raise BookingError("request not found")
        consented = {int(item["uid"]) for item in request["consents"]}
        status = request["status"]
        if status == REQUEST_ACCEPTED and accept and actor.uid in consented:
            return ledger, copy.deepcopy(request), [], changed
        if status == REQUEST_DECLINED and not accept:
            return ledger, copy.deepcopy(request), [], changed
        if status != REQUEST_PENDING:
            raise BookingError(f"request {short} is already {status}")
        if not accept:
            request["status"] = REQUEST_DECLINED
            request["decided_at"] = to_iso(now)
            request["reason"] = f"declined by {actor.username}"
            logs = _decision_logs(actor, request, "request-decline", "declined")
            return ledger, copy.deepcopy(request), logs, True
        if actor.uid in consented:
            return ledger, copy.deepcopy(request), [], changed
        request["consents"].append(
            {"uid": actor.uid, "username": actor.username, "at": to_iso(now)}
        )
        logs = _decision_logs(actor, request, "request-accept", "accepted")
        if {int(item["uid"]) for item in request["consents"]} < required:
            return ledger, copy.deepcopy(request), logs, True

        trial = copy.deepcopy(ledger)
        trial_request = find_request(trial, request["id"])
        assert trial_request is not None
        try:
            applied_logs = _apply_request(trial, config, trial_request, now)
        except (_Void, BookingError) as exc:
            request["status"] = REQUEST_VOID
            request["decided_at"] = to_iso(now)
            request["reason"] = str(exc)
            logs.extend(_decision_logs(actor, request, "request-void", str(exc)))
            return ledger, copy.deepcopy(request), logs, True
        logs.extend(applied_logs)
        return trial, copy.deepcopy(trial_request), logs, True

    return maintained_transaction(store, config, mutate)


def cancel_request(
    store: LedgerStore, config: Config, actor: Actor, request_id: str
) -> dict:
    """Withdraw a pending request as its requester."""
    broker = getattr(store, "broker_cancel_request", None)
    if callable(broker):
        return broker(actor, request_id)
    config = config_for_uid(config, actor.uid)

    def mutate(ledger: dict, now: datetime, changed: bool):
        request = find_request(ledger, request_id)
        if request is None or int(request["requester_uid"]) != actor.uid:
            raise BookingError("request not found")
        if request["status"] == REQUEST_CANCELLED:
            return ledger, copy.deepcopy(request), [], changed
        if request["status"] != REQUEST_PENDING:
            raise BookingError(
                f"request {str(request['id'])[:8]} is already {request['status']}"
            )
        request["status"] = REQUEST_CANCELLED
        request["decided_at"] = to_iso(now)
        request["reason"] = f"cancelled by {actor.username}"
        logs = _decision_logs(actor, request, "request-cancel", "cancelled")
        return ledger, copy.deepcopy(request), logs, True

    return maintained_transaction(store, config, mutate)


def _decision_logs(actor: Actor, request: dict, action: str, message: str) -> List[dict]:
    parties = {
        int(request["requester_uid"]): request["requester_username"],
        **{int(item["uid"]): item["username"] for item in request["required_consenters"]},
    }
    parties.setdefault(actor.uid, actor.username)
    result = str(request["status"])
    return [
        {
            **_request_log(Actor(uid, name), action, request, result, message),
            "actor_uid": actor.uid,
            "actor_username": actor.username,
        }
        for uid, name in sorted(parties.items())
    ]


def _request_log(
    actor: Actor, action: str, request: dict, result: str, message: str
) -> dict:
    return {
        "ts": to_iso(utc_now()),
        "uid": actor.uid,
        "username": actor.username,
        "action": action,
        "reservation_id": None,
        "request_id": request["id"],
        "request_kind": request["kind"],
        "op_id": request.get("op_id"),
        "gpus": list(request["gpus"]),
        "mode": MODE_SHARED if request["kind"] == REQUEST_SHARE else MODE_EXCLUSIVE,
        "start_at": request["start_at"],
        "end_at": request["end_at"],
        "result": result,
        "message": message,
    }


# --------------------------------------------------------------------------
# Applying an accepted request


def _fingerprint(record: dict) -> dict:
    return {
        "uid": int(record["uid"]),
        "gpus": sorted(int(gpu) for gpu in record.get("gpus", [])),
        "start_at": record["start_at"],
        "end_at": record["end_at"],
        "mode": record["mode"],
    }


def _apply_request(
    ledger: dict, config: Config, request: dict, now: datetime
) -> List[dict]:
    """Revalidate and apply; mutates ``ledger`` (a scratch copy) or raises _Void."""
    if request["kind"] == REQUEST_SHARE:
        logs = _apply_share(ledger, config, request, now)
    else:
        logs = _apply_exclusive(ledger, config, request, now)
    request["status"] = REQUEST_ACCEPTED
    request["decided_at"] = to_iso(now)
    request["reason"] = None
    logs.extend(_decision_logs(
        Actor(int(request["requester_uid"]), request["requester_username"]),
        request,
        "request-apply",
        "applied",
    ))
    return logs


def _check_targets(ledger: dict, request: dict) -> List[dict]:
    snapshot = request["snapshot"]
    found = []
    for target_id in request["target_reservation_ids"]:
        record = _find_reservation(ledger, target_id)
        if (
            record is None
            or record.get("status") != STATUS_ACTIVE
            or _fingerprint(record) != snapshot.get(target_id)
        ):
            raise _Void(f"reservation {target_id[:8]} changed after the request was made")
        found.append(record)
    return found


def _apply_share(
    ledger: dict, config: Config, request: dict, now: datetime
) -> List[dict]:
    requester = Actor(int(request["requester_uid"]), request["requester_username"])
    gpus = list(request["gpus"])
    start = parse_iso(request["start_at"])
    end = parse_iso(request["end_at"])
    if end <= now:
        raise _Void("the requested period has already ended")
    effective_start = max(start, floor_to_slot(now, config.slot_minutes))
    policy_reason = booking_policy_conflict(config, effective_start, end, now=now)
    if policy_reason:
        raise _Void(policy_reason)
    targets = _check_targets(ledger, request)
    budget = {
        key: request["reservation"][key]
        for key in ("host_cpus", "host_memory_mb")
        if key in request["reservation"]
    }
    host_reason = host_budget_conflict(ledger, config, effective_start, end, budget)
    if host_reason:
        raise _Void(host_reason)
    index = ReservationIndex.from_ledger(ledger, now)
    current = {
        str(item.record["id"])
        for gpu in gpus
        for item in exclusive_holders_on_gpu(index, gpu, start, end)
    }
    if current != set(request["target_reservation_ids"]):
        raise _Void("a different exclusive reservation now holds these GPUs")
    logs: List[dict] = []
    for record in targets:
        owner = Actor(int(record["uid"]), str(record.get("username", record["uid"])))
        try:
            _require_splittable(record, set(gpus), "share")
        except BookingError as exc:
            raise _Void(str(exc)) from exc
        before = _reservation_edit_state(record)
        covered = set(gpus) & {int(gpu) for gpu in record["gpus"]}
        converted, split_logs = _carve_gpus(ledger, record, covered, owner, now)
        converted["mode"] = MODE_SHARED
        converted["updated_at"] = to_iso(now)
        _append_edit_history(
            converted,
            owner,
            now,
            None,
            _operation_signature("share-request", {"request_id": request["id"]}),
            before,
        )
        logs.extend(split_logs)
        logs.append(
            _log_item(
                owner,
                "edit",
                converted,
                "ok",
                f"shared on GPU {','.join(map(str, sorted(gpus)))} "
                f"by request {str(request['id'])[:8]}",
            )
        )
    new = _new_reservation(request, requester, gpus, effective_start, end, now)
    ledger["reservations"].append(new)
    request["result_reservation_ids"] = [
        new["id"], *[str(item["id"]) for item in targets]
    ]
    logs.append(_log_item(requester, "add", new, "ok", f"created by request {str(request['id'])[:8]}"))
    return logs


def _new_reservation(
    request: dict,
    requester: Actor,
    gpus: Sequence[int],
    start: datetime,
    end: datetime,
    now: datetime,
) -> dict:
    spec = request["reservation"]
    reservation = {
        "id": str(uuid.uuid4()),
        "op_id": request.get("op_id") or str(uuid.uuid4()),
        "uid": requester.uid,
        "username": requester.username,
        "gpus": sorted(int(gpu) for gpu in gpus),
        "mode": MODE_SHARED,
        "start_at": to_iso(start),
        "end_at": to_iso(end),
        "status": STATUS_ACTIVE,
        "created_at": to_iso(now),
        "updated_at": to_iso(now),
        "from_request": request["id"],
    }
    for key in ("host_cpus", "host_memory_mb", "label", "expected_memory_mb"):
        if key in spec:
            reservation[key] = spec[key]
    if request.get("op_id"):
        reservation["operation_signature"] = request.get("operation_signature")
    if isinstance(spec.get("job"), dict):
        reservation["job"] = {
            **spec["job"],
            "status": JOB_PENDING,
            "submitted_at": to_iso(now),
            "claimed_at": None,
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "runner_pid": None,
            "runner_host": None,
        }
    return reservation


def _apply_exclusive(
    ledger: dict, config: Config, request: dict, now: datetime
) -> List[dict]:
    requester = Actor(int(request["requester_uid"]), request["requester_username"])
    gpus = list(request["gpus"])
    reservation_id = request["reservation"]["id"]
    record = _find_reservation(ledger, reservation_id)
    if (
        record is None
        or record.get("status") != STATUS_ACTIVE
        or _fingerprint(record) != request["reservation"]["snapshot"]
    ):
        raise _Void("the reservation to switch changed after the request was made")
    try:
        window = _remaining_window(record, config, now)
        others = _overlapping_others(
            ledger, requester.uid, gpus, window, reservation_id, now
        )
    except BookingError as exc:
        raise _Void(str(exc)) from exc
    _check_targets(ledger, request)
    allowed = set(request["target_reservation_ids"])
    consented = {int(item["uid"]) for item in request["consents"]}
    for other in others:
        if str(other["id"]) not in allowed or int(other["uid"]) not in consented:
            raise _Void("another user's shared reservation now overlaps; ask again")
    logs: List[dict] = []
    released: List[str] = []
    for other in others:
        try:
            _require_releasable(other, set(gpus), window)
        except BookingError as exc:
            raise _Void(str(exc)) from exc
        logs.extend(
            _release_window(ledger, other, set(gpus), window, requester, request, now)
        )
        released.append(str(other["id"]))
    before = _reservation_edit_state(record)
    target, split_logs = _carve_gpus(ledger, record, set(gpus), requester, now)
    logs.extend(split_logs)
    _make_exclusive(target, window[0])
    target["updated_at"] = to_iso(now)
    history_op_id = _append_edit_history(
        target,
        requester,
        now,
        request.get("op_id"),
        request.get("operation_signature")
        or _operation_signature("exclusive-request", {"request_id": request["id"]}),
        before,
    )
    logs.append(
        _log_item(
            requester,
            "edit",
            target,
            "ok",
            f"now exclusive by request {str(request['id'])[:8]}",
            operation_id=history_op_id,
        )
    )
    request["result_reservation_ids"] = [str(target["id"]), *released]
    return logs


def _carve_gpus(
    ledger: dict, record: dict, gpus: set, actor: Actor, now: datetime
) -> Tuple[dict, List[dict]]:
    """Make ``gpus`` of a reservation a record of their own.

    Returns the record covering exactly ``gpus``: the reservation itself when
    it already does, otherwise a new record that continues it (``split_from``)
    while the original keeps the remaining GPUs. History of both is kept.
    """
    all_gpus = sorted(int(gpu) for gpu in record["gpus"])
    if set(all_gpus) == set(gpus):
        return record, []
    if not set(gpus) <= set(all_gpus):
        raise BookingError("GPU is not part of the reservation")
    before = _reservation_edit_state(record)
    record["gpus"] = [gpu for gpu in all_gpus if gpu not in gpus]
    record["updated_at"] = to_iso(now)
    _append_edit_history(
        record,
        actor,
        now,
        None,
        _operation_signature(
            "split", {"reservation_id": record["id"], "gpus": sorted(gpus)}
        ),
        before,
    )
    clone = _clone_record(record, sorted(gpus), now)
    ledger["reservations"].append(clone)
    log = _log_item(
        actor,
        "split",
        clone,
        "ok",
        f"GPU {','.join(map(str, sorted(gpus)))} split from {str(record['id'])[:8]}",
    )
    return clone, [log]


def _clone_record(record: dict, gpus: List[int], now: datetime) -> dict:
    clone = {
        key: copy.deepcopy(value)
        for key, value in record.items()
        if key
        not in {
            "id",
            "op_id",
            "operation_signature",
            "edit_operations",
            "cancel_operation",
            "notifications",
            "job",
        }
    }
    clone.update(
        id=str(uuid.uuid4()),
        op_id=str(uuid.uuid4()),
        gpus=list(gpus),
        split_from=record["id"],
        updated_at=to_iso(now),
    )
    return clone


def _release_pieces(
    record: dict, gpus: set, window: Tuple[datetime, datetime]
) -> List[Tuple[List[int], datetime, datetime]]:
    """What remains of ``record`` after ``gpus`` are released during the window."""
    start = parse_iso(record["start_at"])
    end = parse_iso(record["end_at"])
    all_gpus = sorted(int(gpu) for gpu in record["gpus"])
    released = sorted(set(all_gpus) & gpus)
    kept = [gpu for gpu in all_gpus if gpu not in gpus]
    pieces: List[Tuple[List[int], datetime, datetime]] = []
    if kept:
        pieces.append((kept, start, end))
    if start < window[0]:
        pieces.append((released, start, min(end, window[0])))
    if window[1] < end:
        pieces.append((released, max(start, window[1]), end))
    return pieces


def _require_releasable(
    record: dict, gpus: set, window: Tuple[datetime, datetime]
) -> None:
    if isinstance(record.get("job"), dict) and len(_release_pieces(record, gpus, window)) > 1:
        raise BookingError(
            f"reservation {str(record['id'])[:8]} carries a scheduled command and "
            "would have to be split; ask its owner to split or shorten it first"
        )


def _release_window(
    ledger: dict,
    record: dict,
    gpus: set,
    window: Tuple[datetime, datetime],
    requester: Actor,
    request: dict,
    now: datetime,
) -> List[dict]:
    """Give up ``gpus`` of another user's reservation during ``window``."""
    owner = Actor(int(record["uid"]), str(record.get("username", record["uid"])))
    short = str(request["id"])[:8]
    pieces = _release_pieces(record, gpus, window)
    logs: List[dict] = []
    reason = f"released for exclusive request {short} from {requester.username}"
    if not pieces:
        _cancel_released(record, requester, reason, now)
        logs.append(
            {
                **_log_item(owner, "release", record, "ok", reason),
                "actor_uid": requester.uid,
                "actor_username": requester.username,
            }
        )
    else:
        before = _reservation_edit_state(record)
        first, *rest = pieces
        record["gpus"], record["start_at"], record["end_at"] = (
            list(first[0]),
            to_iso(first[1]),
            to_iso(first[2]),
        )
        record["updated_at"] = to_iso(now)
        _append_notification(record, requester, reason, now)
        _append_edit_history(
            record,
            requester,
            now,
            None,
            _operation_signature("release", {"request_id": request["id"]}),
            before,
        )
        logs.append(
            {
                **_log_item(owner, "release", record, "ok", reason),
                "actor_uid": requester.uid,
                "actor_username": requester.username,
            }
        )
        for piece_gpus, piece_start, piece_end in rest:
            clone = _clone_record(record, list(piece_gpus), now)
            clone["start_at"] = to_iso(piece_start)
            clone["end_at"] = to_iso(piece_end)
            ledger["reservations"].append(clone)
            logs.append(
                {
                    **_log_item(owner, "split", clone, "ok", f"split from {str(record['id'])[:8]}"),
                    "actor_uid": requester.uid,
                    "actor_username": requester.username,
                }
            )
    return logs


def _cancel_released(
    record: dict, requester: Actor, reason: str, now: datetime
) -> None:
    record["status"] = STATUS_CANCELLED
    record["updated_at"] = to_iso(now)
    op_id = str(uuid.uuid4())
    record["cancel_operation"] = {
        "op_id": op_id,
        "signature": _operation_signature(
            "release-cancel", {"reservation_id": record["id"], "reason": reason}
        ),
        "at": to_iso(now),
        "actor_uid": requester.uid,
        "actor_username": requester.username,
        "kind": RELEASED_CANCEL_KIND,
        "reason": reason,
    }
    _append_notification(record, requester, reason, now)
    job = record.get("job")
    if isinstance(job, dict):
        if job.get("status") == JOB_PENDING:
            job["status"] = JOB_CANCELLED
            job["finished_at"] = to_iso(now)
        elif job.get("status") in {JOB_CLAIMED, JOB_RUNNING}:
            job["cancel_requested_at"] = to_iso(now)


def _append_notification(
    record: dict, requester: Actor, reason: str, now: datetime
) -> None:
    notifications = record.get("notifications", [])
    if not isinstance(notifications, list):
        raise BookingError("invalid reservation notification history")
    notification = {
        "id": str(uuid.uuid4()),
        "type": "reservation-released",
        "created_at": to_iso(now),
        "actor_uid": requester.uid,
        "actor_username": requester.username,
        "reason": reason,
        "message": f"Reservation {str(record.get('id'))[:8]}: {reason}",
    }
    record["notifications"] = [*notifications[-127:], notification]
