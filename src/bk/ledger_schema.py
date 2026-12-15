# Modified for the playeriv65 laboratory fork; see NOTICE.
from __future__ import annotations

from datetime import datetime
from typing import Any

from .config import MAX_ANNOUNCEMENT_HISTORY, MAX_GPU_COUNT, MAX_UID
from .models import (
    MODE_EXCLUSIVE,
    MODE_SHARED,
    REQUEST_EXCLUSIVE,
    REQUEST_SHARE,
    REQUEST_STATUSES,
    STATUS_ACTIVE,
    STATUS_CANCELLED,
    STATUS_EXPIRED,
)
from .timeparse import parse_iso


MAX_RESERVATION_ID_LENGTH = 128
MAX_USERNAME_LENGTH = 256
MAX_LABEL_LENGTH = 100
MAX_EDIT_OPERATIONS_PER_RESERVATION = 256
MAX_NOTIFICATIONS_PER_RESERVATION = 128
MAX_SHARE_REQUESTS = 4096
MAX_REQUEST_PARTIES = 256
LEDGER_VERSION = 2
# Ledger policy keys of the removed share-slot model.
REMOVED_POLICY_KEYS = ("max_shared_reservations_per_gpu", "require_shared_memory")


def migrate_ledger_document(data: object) -> object:
    """Upgrade a version 1 ledger to the current version in place.

    Version 2 drops the share-slot model: ``share_units`` disappears from
    reservations and edit history, the slot-sizing policy keys disappear from
    the bound policy, and the share request list is added. Anything that is not
    a version 1 document is returned untouched for the validator to judge.
    """
    if not isinstance(data, dict) or isinstance(data.get("version"), bool):
        return data
    if data.get("version") != 1:
        return data
    reservations = data.get("reservations")
    if isinstance(reservations, list):
        for reservation in reservations:
            if not isinstance(reservation, dict):
                continue
            reservation.pop("share_units", None)
            history = reservation.get("edit_operations")
            if not isinstance(history, list):
                continue
            for item in history:
                if not isinstance(item, dict):
                    continue
                for state_name in ("before", "after"):
                    state = item.get(state_name)
                    if isinstance(state, dict):
                        state.pop("share_units", None)
    policy = data.get("policy")
    if isinstance(policy, dict):
        for key in REMOVED_POLICY_KEYS:
            policy.pop(key, None)
    data.setdefault("share_requests", [])
    data["version"] = LEDGER_VERSION
    return data


def validate_ledger_document(data: object) -> None:
    if not isinstance(data, dict):
        raise ValueError("ledger must be an object")
    version = data.get("version")
    if isinstance(version, bool) or version != LEDGER_VERSION:
        raise ValueError("unsupported ledger version")
    reservations = data.get("reservations")
    if not isinstance(reservations, list):
        raise ValueError("ledger reservations must be a list")
    transaction_id = data.get("last_transaction_id")
    if transaction_id is not None:
        _bounded_text(transaction_id, "last_transaction_id", 128)
    _validate_announcements(data.get("announcements", []))

    seen_ids: set[str] = set()
    seen_operations: set[tuple[int, str]] = set()
    for index, reservation in enumerate(reservations):
        _validate_reservation(reservation, index, seen_ids, seen_operations)
    _validate_share_requests(data.get("share_requests"), seen_ids)


def _validate_share_requests(value: object, reservation_ids: set[str]) -> None:
    if not isinstance(value, list) or len(value) > MAX_SHARE_REQUESTS:
        raise ValueError(
            f"share_requests must be a list of at most {MAX_SHARE_REQUESTS} items"
        )
    seen: set[str] = set()
    for index, item in enumerate(value):
        path = f"share_requests[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{path} must be an object")
        request_id = _bounded_text(item.get("id"), f"{path}.id", MAX_RESERVATION_ID_LENGTH)
        if request_id in seen or request_id in reservation_ids:
            raise ValueError(f"{path}.id is duplicated")
        seen.add(request_id)
        if item.get("kind") not in {REQUEST_SHARE, REQUEST_EXCLUSIVE}:
            raise ValueError(f"{path}.kind must be share or exclusive")
        if item.get("status") not in REQUEST_STATUSES:
            raise ValueError(f"{path}.status is unsupported")
        _uid(item.get("requester_uid"), f"{path}.requester_uid")
        _bounded_text(
            item.get("requester_username"),
            f"{path}.requester_username",
            MAX_USERNAME_LENGTH,
        )
        gpus = item.get("gpus")
        if not isinstance(gpus, list) or not gpus or len(gpus) > MAX_GPU_COUNT:
            raise ValueError(f"{path}.gpus must be a non-empty GPU list")
        for gpu in gpus:
            if isinstance(gpu, bool) or not isinstance(gpu, int) or not 0 <= gpu < MAX_GPU_COUNT:
                raise ValueError(f"{path}.gpus contains an invalid GPU")
        start = _timestamp(item.get("start_at"), f"{path}.start_at")
        end = _timestamp(item.get("end_at"), f"{path}.end_at")
        if start >= end:
            raise ValueError(f"{path}.end_at must be later than start_at")
        for field in ("created_at", "expires_at"):
            _timestamp(item.get(field), f"{path}.{field}")
        if item.get("decided_at") is not None:
            _timestamp(item["decided_at"], f"{path}.decided_at")
        if item.get("reason") is not None:
            _bounded_text(item["reason"], f"{path}.reason", 512)
        targets = item.get("target_reservation_ids")
        if (
            not isinstance(targets, list)
            or not targets
            or len(targets) > MAX_REQUEST_PARTIES
        ):
            raise ValueError(f"{path}.target_reservation_ids must be a non-empty list")
        for target in targets:
            _bounded_text(target, f"{path}.target_reservation_ids[]", MAX_RESERVATION_ID_LENGTH)
        for field in ("required_consenters", "consents"):
            parties = item.get(field)
            if not isinstance(parties, list) or len(parties) > MAX_REQUEST_PARTIES:
                raise ValueError(f"{path}.{field} must be a list")
            for party in parties:
                if not isinstance(party, dict):
                    raise ValueError(f"{path}.{field} entries must be objects")
                _uid(party.get("uid"), f"{path}.{field}[].uid")
                _bounded_text(
                    party.get("username"),
                    f"{path}.{field}[].username",
                    MAX_USERNAME_LENGTH,
                )
                if party.get("at") is not None:
                    _timestamp(party["at"], f"{path}.{field}[].at")
        if not isinstance(item.get("snapshot"), dict):
            raise ValueError(f"{path}.snapshot must be an object")
        if not isinstance(item.get("reservation"), dict):
            raise ValueError(f"{path}.reservation must be an object")


def _validate_reservation(
    reservation: object,
    index: int,
    seen_ids: set[str],
    seen_operations: set[tuple[int, str]],
) -> None:
    path = f"reservations[{index}]"
    if not isinstance(reservation, dict):
        raise ValueError(f"{path} must be an object")

    reservation_id = _bounded_text(
        reservation.get("id"),
        f"{path}.id",
        MAX_RESERVATION_ID_LENGTH,
    )
    if reservation_id in seen_ids:
        raise ValueError(f"{path}.id duplicates reservation {reservation_id!r}")
    seen_ids.add(reservation_id)

    uid = _uid(reservation.get("uid"), f"{path}.uid")
    username = reservation.get("username")
    if username is not None:
        _bounded_text(username, f"{path}.username", MAX_USERNAME_LENGTH)

    if reservation.get("label") is not None:
        _bounded_text(reservation["label"], f"{path}.label", MAX_LABEL_LENGTH)

    mode = reservation.get("mode")
    if mode not in {MODE_SHARED, MODE_EXCLUSIVE}:
        raise ValueError(f"{path}.mode must be shared or exclusive")
    status = reservation.get("status")
    if status not in {STATUS_ACTIVE, STATUS_CANCELLED, STATUS_EXPIRED}:
        raise ValueError(f"{path}.status is unsupported")

    gpus = reservation.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        raise ValueError(f"{path}.gpus must be a non-empty list")
    if len(gpus) > MAX_GPU_COUNT:
        raise ValueError(f"{path}.gpus contains too many entries")
    normalized_gpus = []
    for gpu_index, gpu in enumerate(gpus):
        if isinstance(gpu, bool) or not isinstance(gpu, int):
            raise ValueError(f"{path}.gpus[{gpu_index}] must be an integer")
        if gpu < 0 or gpu >= MAX_GPU_COUNT:
            raise ValueError(
                f"{path}.gpus[{gpu_index}] must be between 0 and {MAX_GPU_COUNT - 1}"
            )
        normalized_gpus.append(gpu)
    if len(set(normalized_gpus)) != len(normalized_gpus):
        raise ValueError(f"{path}.gpus must not contain duplicates")

    start = _timestamp(reservation.get("start_at"), f"{path}.start_at")
    end = _timestamp(reservation.get("end_at"), f"{path}.end_at")
    if start >= end:
        raise ValueError(f"{path}.end_at must be later than start_at")
    for field in ("created_at", "updated_at", "exclusive_from"):
        if reservation.get(field) is not None:
            _timestamp(reservation[field], f"{path}.{field}")
    if reservation.get("exclusive_from") is not None and mode != MODE_EXCLUSIVE:
        raise ValueError(f"{path}.exclusive_from requires exclusive mode")

    _optional_positive_integer(
        reservation.get("expected_memory_mb"),
        f"{path}.expected_memory_mb",
    )
    for field in ("host_cpus", "host_memory_mb"):
        _optional_positive_integer(reservation.get(field), f"{path}.{field}")
    operation_id = reservation.get("op_id")
    if operation_id is not None:
        operation_id = _bounded_text(operation_id, f"{path}.op_id", 128)
        _register_operation_id(uid, operation_id, f"{path}.op_id", seen_operations)
    if reservation.get("operation_signature") is not None:
        _bounded_text(
            reservation["operation_signature"],
            f"{path}.operation_signature",
            128,
        )

    job = reservation.get("job")
    if job is not None and not isinstance(job, dict):
        raise ValueError(f"{path}.job must be an object or null")
    history = reservation.get("edit_operations")
    if history is not None:
        _validate_edit_operations(history, path, uid, seen_operations)
    cancellation = reservation.get("cancel_operation")
    if cancellation is not None:
        _validate_cancel_operation(cancellation, path, uid, seen_operations)
    notifications = reservation.get("notifications")
    if notifications is not None:
        _validate_notifications(notifications, path)


def _validate_edit_operations(
    value: object,
    reservation_path: str,
    uid: int,
    seen_operations: set[tuple[int, str]],
) -> None:
    path = f"{reservation_path}.edit_operations"
    if not isinstance(value, list):
        raise ValueError(f"{path} must be a list")
    if len(value) > MAX_EDIT_OPERATIONS_PER_RESERVATION:
        raise ValueError(
            f"{path} exceeds {MAX_EDIT_OPERATIONS_PER_RESERVATION} entries"
        )
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_path} must be an object")
        operation_id = _bounded_text(item.get("op_id"), f"{item_path}.op_id", 128)
        _bounded_text(item.get("signature"), f"{item_path}.signature", 128)
        _register_operation_id(uid, operation_id, f"{item_path}.op_id", seen_operations)
        if item.get("at") is not None:
            _timestamp(item["at"], f"{item_path}.at")
        if item.get("actor_uid") is not None:
            _uid(item["actor_uid"], f"{item_path}.actor_uid")
        if item.get("actor_username") is not None:
            _bounded_text(
                item["actor_username"],
                f"{item_path}.actor_username",
                MAX_USERNAME_LENGTH,
            )
        for state_name in ("before", "after"):
            if item.get(state_name) is not None:
                _validate_edit_state(item[state_name], f"{item_path}.{state_name}")


def _validate_edit_state(value: object, path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    gpus = value.get("gpus")
    if not isinstance(gpus, list) or not gpus or len(gpus) > MAX_GPU_COUNT:
        raise ValueError(f"{path}.gpus must be a non-empty GPU list")
    normalized = []
    for index, gpu in enumerate(gpus):
        if isinstance(gpu, bool) or not isinstance(gpu, int) or not 0 <= gpu < MAX_GPU_COUNT:
            raise ValueError(f"{path}.gpus[{index}] is invalid")
        normalized.append(gpu)
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{path}.gpus contains duplicates")
    if value.get("mode") not in {MODE_SHARED, MODE_EXCLUSIVE}:
        raise ValueError(f"{path}.mode must be shared or exclusive")
    start = _timestamp(value.get("start_at"), f"{path}.start_at")
    end = _timestamp(value.get("end_at"), f"{path}.end_at")
    if start >= end:
        raise ValueError(f"{path}.end_at must be later than start_at")
    _optional_positive_integer(
        value.get("expected_memory_mb"),
        f"{path}.expected_memory_mb",
    )


def _validate_cancel_operation(
    value: object,
    reservation_path: str,
    uid: int,
    seen_operations: set[tuple[int, str]],
) -> None:
    path = f"{reservation_path}.cancel_operation"
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    operation_id = _bounded_text(value.get("op_id"), f"{path}.op_id", 128)
    _bounded_text(value.get("signature"), f"{path}.signature", 128)
    _register_operation_id(uid, operation_id, f"{path}.op_id", seen_operations)
    if value.get("at") is not None:
        _timestamp(value["at"], f"{path}.at")
    if value.get("actor_uid") is not None:
        _uid(value["actor_uid"], f"{path}.actor_uid")
    if value.get("actor_username") is not None:
        _bounded_text(value["actor_username"], f"{path}.actor_username", MAX_USERNAME_LENGTH)
    if value.get("kind") is not None and value["kind"] not in {"owner", "administrator", "released"}:
        raise ValueError(f"{path}.kind is unsupported")
    if value.get("reason") is not None:
        _bounded_text(value["reason"], f"{path}.reason", 512)


def _validate_notifications(value: object, reservation_path: str) -> None:
    path = f"{reservation_path}.notifications"
    if not isinstance(value, list) or len(value) > MAX_NOTIFICATIONS_PER_RESERVATION:
        raise ValueError(f"{path} must contain at most {MAX_NOTIFICATIONS_PER_RESERVATION} items")
    seen = set()
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_path} must be an object")
        notification_id = _bounded_text(item.get("id"), f"{item_path}.id", 128)
        if notification_id in seen:
            raise ValueError(f"{item_path}.id is duplicated")
        seen.add(notification_id)
        _bounded_text(item.get("type"), f"{item_path}.type", 64)
        _timestamp(item.get("created_at"), f"{item_path}.created_at")
        _uid(item.get("actor_uid"), f"{item_path}.actor_uid")
        _bounded_text(
            item.get("actor_username"),
            f"{item_path}.actor_username",
            MAX_USERNAME_LENGTH,
        )
        _bounded_text(item.get("reason"), f"{item_path}.reason", 512)
        _bounded_text(item.get("message"), f"{item_path}.message", 1024)


def _validate_announcements(value: object) -> None:
    if not isinstance(value, list) or len(value) > MAX_ANNOUNCEMENT_HISTORY:
        raise ValueError(
            f"announcements must contain at most {MAX_ANNOUNCEMENT_HISTORY} items"
        )
    seen = set()
    for index, item in enumerate(value):
        path = f"announcements[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{path} must be an object")
        announcement_id = _bounded_text(item.get("id"), f"{path}.id", 128)
        if announcement_id in seen:
            raise ValueError(f"{path}.id is duplicated")
        seen.add(announcement_id)
        if item.get("level") not in {"info", "warning", "critical"}:
            raise ValueError(f"{path}.level is unsupported")
        _bounded_multiline_text(item.get("message"), f"{path}.message", 1024)
        created = _timestamp(item.get("created_at"), f"{path}.created_at")
        if item.get("updated_at") is not None:
            _timestamp(item.get("updated_at"), f"{path}.updated_at")
        starts = _timestamp(item.get("starts_at"), f"{path}.starts_at")
        expires = _timestamp(item.get("expires_at"), f"{path}.expires_at")
        if expires <= starts or created > expires:
            raise ValueError(f"{path} has an invalid time window")
        _uid(item.get("actor_uid"), f"{path}.actor_uid")
        _bounded_text(
            item.get("actor_username"),
            f"{path}.actor_username",
            MAX_USERNAME_LENGTH,
        )
        if item.get("archived_at") is not None:
            _timestamp(item.get("archived_at"), f"{path}.archived_at")
            _uid(item.get("archived_by_uid"), f"{path}.archived_by_uid")
            _bounded_text(
                item.get("archived_by_username"),
                f"{path}.archived_by_username",
                MAX_USERNAME_LENGTH,
            )


def _register_operation_id(
    uid: int,
    operation_id: str,
    path: str,
    seen_operations: set[tuple[int, str]],
) -> None:
    key = uid, operation_id
    if key in seen_operations:
        raise ValueError(f"{path} duplicates operation ID {operation_id!r} for UID {uid}")
    seen_operations.add(key)


def _uid(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{path} must be an integer UID")
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{path} must be an integer UID") from exc
    if parsed < 0 or parsed > MAX_UID:
        raise ValueError(f"{path} must be between 0 and {MAX_UID}")
    return parsed


def _timestamp(value: object, path: str) -> datetime:
    if not isinstance(value, str) or not value or len(value) > 64:
        raise ValueError(f"{path} must be an ISO 8601 timestamp")
    try:
        return parse_iso(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{path} must be an ISO 8601 timestamp: {exc}") from exc


def _bounded_text(value: Any, path: str, limit: int) -> str:
    if not isinstance(value, str) or not value or len(value) > limit:
        raise ValueError(f"{path} must contain 1-{limit} characters")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{path} must not contain control characters")
    return value


def _bounded_multiline_text(value: Any, path: str, limit: int) -> str:
    if not isinstance(value, str) or not value or len(value) > limit:
        raise ValueError(f"{path} must contain 1-{limit} characters")
    if any(ord(char) < 32 and char not in "\t\n" for char in value):
        raise ValueError(f"{path} must not contain control characters")
    return value


def _optional_positive_integer(value: object, path: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{path} must be a positive integer")
