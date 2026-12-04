# Modified for the playeriv65 laboratory fork; see NOTICE.
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence

from . import __version__
from .admin_info import administrator_info
from .advisor import GpuAdvice, build_gpu_advice
from .agent_booking import agent_booking_document
from .allocator import AllocatorDecision, apply_external_allocator
from .collector_status import monitor_sample_summary
from .config import Config
from .gpu_access import config_for_uid, gpu_allowance, require_gpus_allowed
from .gpu_model import apply_model_filter
from .granularity import floor_to_slot, is_slot_aligned, slot_phrase
from .ledger_schema import MAX_EDIT_OPERATIONS_PER_RESERVATION
from .host_resources import normalize_host_budget
from .models import (
    MODE_EXCLUSIVE,
    MODE_SHARED,
    Actor,
    BookingError,
    BookingRequest,
    BookingResult,
    EditRequest,
)
from .node_identity import stable_node_identity
from .policy import DAEMON_POLICY_EXIT_CODE, validate_ledger_policy
from .scheduler import (
    add_booking,
    booking_end,
    cancel_booking,
    edit_booking,
    find_applied_create,
    find_applied_edit,
    find_earliest_slot,
    list_active,
    reservation_pressure_scores,
    shared_memory_headroom_for_reservation,
)
from .sharing import (
    inferred_share_memory_mb,
    normalize_share_units,
    reservation_share_units,
)
from .storage import AUDIT_SCHEMA_VERSION, LedgerStore
from .usage import USAGE_UNRESERVED, USAGE_WRONG_GPU, classify_process_usage
from .timeparse import normalize_queue_start, parse_iso, to_iso, utc_now
from .usage_store import UsageAuditStore
from .usage_schema import USAGE_API_VERSION
from .worker import (
    JOB_SPEC_ORPHAN_GRACE_SECONDS,
    WORKER_BUSY_EXIT_CODE,
    WORKER_WAITING_EXIT_CODE,
    JobSpecCleanupResult,
    capture_job_environment,
    cleanup_job_specs,
    delete_job_spec,
    job_submission_identity,
    prepare_job_spec,
    validate_job_submission,
)
from .worker_status import inspect_worker_status
from .worker_guidance import WORKER_FOREGROUND_COMMAND, WorkerGuidance


AGENT_SCHEMA_VERSION = "bk.agent.v1"


def resolve_booking_mode(
    config: Config, mode: Optional[str], share_units: Optional[int] = None
) -> str:
    """Return the effective booking mode.

    An explicit mode wins; asking for shared slots opts into sharing; otherwise
    the server's ``default_mode`` applies.
    """
    if mode is not None:
        return mode
    if share_units is not None:
        return MODE_SHARED
    return config.default_mode



@dataclass(frozen=True)
class BookingSubmission:
    result: BookingResult
    advice: GpuAdvice
    allocator: AllocatorDecision
    share_capacity_units: int
    worker_status: Optional[dict] = None
    # GPU index -> other users running there now with no booking on it; empty if none.
    unbooked_users: Dict[int, List[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class CancellationSubmission:
    reservation: dict
    cleanup: JobSpecCleanupResult


def resolve_booking_start(
    start_at: Optional[datetime],
    queue: bool,
    slot_minutes: int,
    now: Optional[datetime] = None,
) -> tuple[datetime, bool]:
    """Return (start, allow_queue) for a new booking; the one place that decides it.

    Without a start the request means "from now": the current slice, exact, so a
    busy GPU is a conflict. Earliest-slot queueing happens only when asked for
    explicitly with ``queue``; an explicit start is always exact.
    """
    if start_at is not None and queue:
        raise BookingError("an explicit start and queueing are mutually exclusive")
    if start_at is not None:
        return start_at, False
    current = (now or utc_now()).astimezone(timezone.utc)
    if queue:
        return current, True
    return floor_to_slot(current, slot_minutes), False


def submit_booking(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    *,
    count: int,
    duration_seconds: int,
    start_at: datetime,
    mode: Optional[str] = None,
    preferred_gpus: Optional[Sequence[int]] = None,
    excluded_gpus: Optional[Sequence[int]] = None,
    model: Optional[str] = None,
    expected_memory_mb: Optional[int] = None,
    share_units: Optional[int] = None,
    allow_queue: bool = True,
    operation_id: Optional[str] = None,
    command_argv: Optional[List[str]] = None,
    working_directory: Optional[str] = None,
    advice: Optional[GpuAdvice] = None,
    host_cpus: Optional[int] = None,
    host_memory_mb: Optional[int] = None,
    label: Optional[str] = None,
) -> BookingSubmission:
    require_gpus_allowed(config, actor.uid, preferred_gpus, count)
    config = config_for_uid(config, actor.uid)
    mode = resolve_booking_mode(config, mode, share_units)
    generated_at = utc_now()
    excluded_gpus = apply_model_filter(
        config,
        model,
        preferred_gpus=preferred_gpus,
        excluded_gpus=excluded_gpus,
        count=count,
    ).excluded_gpus
    effective_start = (
        normalize_queue_start(start_at, generated_at, config.slot_minutes)
        if allow_queue
        else start_at
    )
    expected_memory_mb, prepared_advice = _resolve_auto_memory_budget(
        config,
        mode,
        expected_memory_mb,
        share_units,
        preferred_gpus,
        excluded_gpus,
        advice,
    )
    effective_share_units = _validate_recommendation_request(
        config,
        count,
        duration_seconds,
        effective_start,
        mode,
        expected_memory_mb,
        allow_queue,
        share_units,
    )
    if command_argv is not None and working_directory is None:
        working_directory = os.getcwd()
    job_environment = capture_job_environment() if command_argv is not None else None
    job_identity = (
        job_submission_identity(
            actor,
            command_argv,
            str(working_directory),
            execution_environment=job_environment,
        )
        if command_argv is not None
        else None
    )
    ledger = store.load()
    validate_ledger_policy(ledger, config)
    replay = find_applied_create(
        ledger,
        config,
        BookingRequest(
            actor=actor,
            host_cpus=host_cpus,
            host_memory_mb=host_memory_mb,
            label=label,
            count=count,
            duration_seconds=duration_seconds,
            start_at=effective_start,
            mode=mode,
            preferred_gpus=list(preferred_gpus) if preferred_gpus is not None else None,
            excluded_gpus=list(excluded_gpus) if excluded_gpus is not None else None,
            op_id=operation_id,
            allow_queue=allow_queue,
            job_digest=job_identity.digest if job_identity else None,
            job_summary=job_identity.summary if job_identity else None,
            job_digest_aliases=(
                list(job_identity.legacy_digests) if job_identity else None
            ),
            expected_memory_mb=expected_memory_mb,
            share_units=effective_share_units if mode == MODE_SHARED else None,
        ),
    )
    if replay is not None:
        return _replayed_submission(
            config,
            actor,
            replay,
            advice,
            generated_at,
        )
    if command_argv is not None:
        validate_job_submission(
            actor,
            command_argv,
            str(working_directory),
            execution_environment=job_environment,
        )
    gpu_advice = prepared_advice or build_gpu_advice(config)
    allocator = _allocation_decision(
        config,
        store,
        actor,
        gpu_advice,
        count,
        duration_seconds,
        effective_start,
        mode,
        preferred_gpus,
        excluded_gpus,
        expected_memory_mb,
        effective_share_units,
    )
    job_spec = (
        prepare_job_spec(
            config,
            actor,
            command_argv,
            str(working_directory),
            execution_environment=job_environment,
        )
        if command_argv is not None
        else None
    )
    active_before = list_active(store.load(), utc_now())
    try:
        result = add_booking(
            store,
            config,
            BookingRequest(
                actor=actor,
                host_cpus=host_cpus,
                host_memory_mb=host_memory_mb,
                label=label,
                count=count,
                duration_seconds=duration_seconds,
                start_at=effective_start,
                mode=mode,
                preferred_gpus=list(preferred_gpus)
                if preferred_gpus is not None
                else None,
                excluded_gpus=(
                    list(excluded_gpus) if excluded_gpus is not None else None
                ),
                gpu_order=allocator.order,
                gpu_scores=allocator.scores,
                op_id=operation_id,
                allow_queue=allow_queue,
                job_spec_id=job_spec.spec_id if job_spec else None,
                job_digest=job_spec.digest if job_spec else None,
                job_summary=job_spec.summary if job_spec else None,
                job_digest_aliases=(
                    list(job_identity.legacy_digests) if job_identity else None
                ),
                expected_memory_mb=expected_memory_mb,
                gpu_memory_capacity_mb=gpu_advice.memory_capacities_mb,
                share_units=effective_share_units if mode == MODE_SHARED else None,
            ),
        )
    except BaseException:
        if job_spec is not None:
            _cleanup_unreferenced_job_spec(
                config,
                store,
                job_spec.spec_id,
                suppress_interrupts=True,
            )
        raise
    if job_spec is not None and (
        not result.created
        or result.reservation.get("job", {}).get("spec_id") != job_spec.spec_id
    ):
        _cleanup_unreferenced_job_spec(config, store, job_spec.spec_id)
    return BookingSubmission(
        result,
        gpu_advice,
        allocator,
        config.max_shared_users,
        _scheduled_job_worker_status(config, actor, result.reservation),
        _unbooked_users_on_selected(actor, result, gpu_advice, active_before),
    )


def _unbooked_users_on_selected(
    actor: Actor, result: BookingResult, advice: GpuAdvice, active_before: List[dict]
) -> Dict[int, List[str]]:
    """Other users with a live GPU process on the new booking's GPUs and no booking on them.

    Booking such a GPU succeeds; the caller reports who to talk to. Only a booking that
    is active now can collide with a running process, so queued ones report nothing.
    ``active_before`` is the ledger's active reservations read before the booking was added.
    """
    reservation = result.reservation
    now = utc_now()
    if not result.created or result.queued or parse_iso(reservation["start_at"]) > now:
        return {}
    others = [item for item in active_before if item.get("id") != reservation.get("id")]
    selected = {int(gpu) for gpu in reservation.get("gpus", [])}
    found: Dict[int, set] = {}
    snapshots = [item for item in advice.snapshots if item.index in selected]
    for gpu, rows in classify_process_usage(snapshots, others, now).items():
        for row in rows:
            if row.status in (USAGE_UNRESERVED, USAGE_WRONG_GPU) and row.process.uid != actor.uid:
                owner = row.process.username or str(row.process.uid)
                found.setdefault(gpu, set()).add(owner)
    return {gpu: sorted(users) for gpu, users in sorted(found.items())}


def submit_edit(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    reservation_id: str,
    *,
    duration_seconds: Optional[int] = None,
    start_at: Optional[datetime] = None,
    mode: Optional[str] = None,
    preferred_gpus: Optional[Sequence[int]] = None,
    excluded_gpus: Optional[Sequence[int]] = None,
    model: Optional[str] = None,
    count: Optional[int] = None,
    expected_memory_mb: Optional[int] = None,
    update_expected_memory: bool = False,
    share_units: Optional[int] = None,
    update_share_units: bool = False,
    allow_queue: bool = False,
    operation_id: Optional[str] = None,
    advice: Optional[GpuAdvice] = None,
    host_cpus: Optional[int] = None,
    host_memory_mb: Optional[int] = None,
) -> BookingSubmission:
    require_gpus_allowed(config, actor.uid, preferred_gpus, count)
    config = config_for_uid(config, actor.uid)
    generated_at = utc_now()
    ledger = store.load()
    validate_ledger_policy(ledger, config)
    reservation = next(
        (
            item
            for item in ledger.get("reservations", [])
            if item.get("id") == reservation_id
        ),
        None,
    )
    if reservation is None:
        raise BookingError("reservation not found")
    if int(reservation.get("uid", -1)) != actor.uid:
        raise BookingError("permission denied: reservation belongs to another UID")
    if count is not None and count < 1:
        raise BookingError("GPU count must be >= 1")
    if duration_seconds is not None and duration_seconds <= 0:
        raise BookingError("duration must be positive")
    excluded_gpus = apply_model_filter(
        config,
        model,
        preferred_gpus=preferred_gpus,
        excluded_gpus=excluded_gpus,
        count=count if count is not None else len(reservation.get("gpus", [])),
    ).excluded_gpus

    current_start = _reservation_datetime(reservation, "start_at")
    current_end = _reservation_datetime(reservation, "end_at")
    effective_duration = (
        int((current_end - current_start).total_seconds())
        if duration_seconds is None
        else duration_seconds
    )
    effective_start = current_start if start_at is None else start_at
    effective_mode = str(reservation.get("mode", MODE_SHARED)) if mode is None else mode
    effective_memory = (
        expected_memory_mb
        if update_expected_memory
        else _optional_int(reservation.get("expected_memory_mb"))
    )
    if effective_mode == MODE_SHARED:
        effective_share_units = (
            share_units
            if update_share_units
            else (
                reservation_share_units(reservation, config.max_shared_users)
                if reservation.get("mode") == MODE_SHARED
                else None
            )
        )
    else:
        effective_share_units = share_units if update_share_units else None
    effective_preferred = preferred_gpus
    if effective_preferred is None and count is None and excluded_gpus is None:
        effective_preferred = [int(gpu) for gpu in reservation.get("gpus", [])]
    effective_count = (
        count
        if count is not None
        else (
            len(effective_preferred)
            if effective_preferred is not None
            else len(reservation.get("gpus", []))
        )
    )
    original_effective_memory = effective_memory
    effective_memory, prepared_advice = _resolve_auto_memory_budget(
        config,
        effective_mode,
        effective_memory,
        effective_share_units,
        effective_preferred,
        excluded_gpus,
        advice,
    )
    inferred_memory = (
        original_effective_memory is None and effective_memory is not None
    )
    request_updates_memory = update_expected_memory or inferred_memory
    request_memory = effective_memory if request_updates_memory else expected_memory_mb
    replay_request = EditRequest(
        actor=actor,
        reservation_id=reservation_id,
        op_id=operation_id,
        start_at=start_at,
        duration_seconds=duration_seconds,
        mode=mode,
        preferred_gpus=list(preferred_gpus) if preferred_gpus is not None else None,
        excluded_gpus=list(excluded_gpus) if excluded_gpus is not None else None,
        count=count,
        allow_queue=allow_queue,
        expected_memory_mb=request_memory,
        update_expected_memory=request_updates_memory,
        share_units=share_units,
        update_share_units=update_share_units,
    )
    replay = find_applied_edit(ledger, config, replay_request)
    if replay is not None:
        return _replayed_submission(
            config,
            actor,
            replay,
            prepared_advice,
            generated_at,
        )
    normalized_share_units = _validate_recommendation_request(
        config,
        effective_count,
        effective_duration,
        effective_start,
        effective_mode,
        effective_memory,
        allow_queue,
        effective_share_units,
    )

    gpu_advice = prepared_advice or build_gpu_advice(config)
    allocator = _allocation_decision(
        config,
        store,
        actor,
        gpu_advice,
        effective_count,
        effective_duration,
        effective_start,
        effective_mode,
        effective_preferred,
        excluded_gpus,
        effective_memory,
        normalized_share_units,
    )
    result = edit_booking(
        store,
        config,
        EditRequest(
            actor=actor,
            host_cpus=host_cpus,
            host_memory_mb=host_memory_mb,
            reservation_id=reservation_id,
            op_id=operation_id,
            start_at=start_at,
            duration_seconds=duration_seconds,
            mode=mode,
            preferred_gpus=list(preferred_gpus) if preferred_gpus is not None else None,
            excluded_gpus=list(excluded_gpus) if excluded_gpus is not None else None,
            gpu_order=allocator.order,
            gpu_scores=allocator.scores,
            count=count,
            allow_queue=allow_queue,
            expected_memory_mb=request_memory,
            update_expected_memory=request_updates_memory,
            gpu_memory_capacity_mb=gpu_advice.memory_capacities_mb,
            share_units=share_units,
            update_share_units=update_share_units,
        ),
    )
    return BookingSubmission(
        result,
        gpu_advice,
        allocator,
        config.max_shared_users,
        _scheduled_job_worker_status(config, actor, result.reservation),
    )


def submit_cancellation(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    reservation_id: str,
    *,
    operation_id: Optional[str] = None,
) -> CancellationSubmission:
    reservation = cancel_booking(
        store,
        reservation_id,
        actor,
        operation_id,
    )
    transaction_warning = store.last_warning
    if actor.uid != os.getuid():
        # Acting for another user (bk --as): their private specs are cleaned
        # by their own worker, never by this process.
        cleanup = JobSpecCleanupResult()
    else:
        try:
            cleanup = cleanup_job_specs(config, store, actor)
        except (BookingError, OSError, ValueError) as exc:
            cleanup = JobSpecCleanupResult(
                failed=1,
                warnings=(f"private job spec cleanup failed: {exc}",),
            )
    warnings = [item for item in (transaction_warning, store.last_warning) if item]
    if cleanup.failed:
        detail = cleanup.warnings[0] if cleanup.warnings else "unknown cleanup error"
        warnings.append(f"{cleanup.failed} private job spec cleanup issue(s): {detail}")
    store.last_warning = "; ".join(dict.fromkeys(warnings)) or None
    return CancellationSubmission(reservation, cleanup)


def _cleanup_unreferenced_job_spec(
    config: Config,
    store: LedgerStore,
    spec_id: str,
    *,
    suppress_interrupts: bool = False,
) -> None:
    prior_warning = store.last_warning
    try:
        ledger = store.load()
    except BaseException as exc:
        _append_store_warning(
            store,
            prior_warning,
            f"private job spec {spec_id[:8]} retained because ledger state could not be verified: "
            f"{type(exc).__name__}",
        )
        if not suppress_interrupts and not isinstance(exc, Exception):
            raise
        return

    load_warning = store.last_warning
    referenced = any(
        isinstance(reservation, dict)
        and isinstance(reservation.get("job"), dict)
        and reservation["job"].get("spec_id") == spec_id
        for reservation in ledger.get("reservations", [])
    )
    if referenced:
        _append_store_warning(store, prior_warning, load_warning)
        return
    try:
        delete_job_spec(config, spec_id)
    except BaseException as exc:
        _append_store_warning(
            store,
            prior_warning,
            load_warning,
            f"unused private job spec {spec_id[:8]} cleanup deferred: {type(exc).__name__}",
        )
        if not suppress_interrupts and not isinstance(exc, Exception):
            raise
        return
    _append_store_warning(store, prior_warning, load_warning)


def _append_store_warning(store: LedgerStore, *messages: Optional[str]) -> None:
    values = [message for message in (store.last_warning, *messages) if message]
    store.last_warning = "; ".join(dict.fromkeys(values)) or None


def agent_capabilities(config: Config) -> dict:
    return {
        "read_only_recommendation": True,
        "idempotent_booking": True,
        "idempotent_edit": True,
        "idempotent_cancel": True,
        "operation_status": True,
        "preflight_idempotent_replay": True,
        "weighted_shared_capacity": True,
        "configurable_booking_granularity": True,
        "idempotent_edit_history_limit": MAX_EDIT_OPERATIONS_PER_RESERVATION,
        "structured_cancel": True,
        "service_broker": config.storage_transport == "broker",
        "kernel_peer_credentials": config.storage_transport == "broker",
        "service_owned_ledger": config.storage_transport == "broker",
        "scheduled_jobs": True,
        "scheduled_job_path_snapshot": True,
        "scheduled_job_live_guard": config.worker_live_guard,
        "single_worker_lease": True,
        "worker_liveness": True,
        "worker_instance_binding": True,
        "daemon_policy_guard": True,
        "scheduled_job_crash_recovery": True,
        "private_job_specs": True,
        "private_job_spec_cleanup": True,
        "private_job_spec_orphan_grace_seconds": JOB_SPEC_ORPHAN_GRACE_SECONDS,
        "bounded_private_job_logs": True,
        "private_job_log_cleanup": True,
        "bounded_personal_audit_log": True,
        "audit_api_schema": AUDIT_SCHEMA_VERSION,
        "versioned_usage_history": True,
        "configurable_monitor_cadence": True,
        "collector_liveness": True,
        "usage_api_schema": USAGE_API_VERSION,
        "external_allocator_is_advisory": True,
        "external_allocator_configured": bool(config.allocator_command),
        "request_gpu_exclusions": True,
        "request_gpu_model_filter": True,
        "administrator_gpu_eligibility_policy": True,
        "federated_node_identity": True,
    }


def build_agent_context(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    *,
    at: Optional[datetime] = None,
    advice: Optional[GpuAdvice] = None,
) -> dict:
    generated_at = at or utc_now()
    allowance = gpu_allowance(config, actor.uid)
    config = config_for_uid(config, actor.uid)
    ledger = store.load()
    validate_ledger_policy(ledger, config)
    active = list_active(ledger, generated_at)
    gpu_advice = advice or build_gpu_advice(config, at=generated_at)
    collector = UsageAuditStore(
        config.data_dir,
        config.lock_timeout_seconds,
        config.file_mode,
        config.dir_mode,
        config.storage_gid,
    ).load_collector_status(
        now=generated_at,
        expected_gpu_count=config.gpu_count,
    )
    worker_status = inspect_worker_status(config, actor, at=generated_at)
    return {
        "schema_version": AGENT_SCHEMA_VERSION,
        "kind": "context",
        "generated_at": to_iso(generated_at),
        "software": {"name": "gpubk", "version": __version__},
        "node": stable_node_identity(),
        "actor": {"uid": actor.uid, "username": actor.username},
        "administrator": administrator_info(config).as_dict(),
        "policy": {
            "host_cpu_capacity": config.host_cpu_capacity,
            "host_memory_capacity_mb": config.host_memory_capacity_mb,
            "default_host_cpus": config.default_host_cpus,
            "default_host_memory_mb": config.default_host_memory_mb,
            "no_show_grace_seconds": config.no_show_grace_seconds,
            "rootless": config.rootless,
            "gpu_count": config.gpu_count,
            "enabled_gpus": list(config.enabled_gpus),
            "disabled_gpus": list(config.disabled_gpus),
            "account_gpu_allowlist": (
                None
                if allowance is None
                else {
                    "allowed_gpus": list(allowance.allowed),
                    "source": "systemd user slice DeviceAllow",
                    "files": list(allowance.sources),
                    "note": allowance.note,
                }
            ),
            "gpu_priority": {
                str(gpu): priority for gpu, priority in config.gpu_priority
            },
            "default_mode": config.default_mode,
            "modes": [MODE_SHARED, MODE_EXCLUSIVE],
            "granularity_minutes": config.slot_minutes,
            "max_shared_reservations_per_gpu": config.max_shared_users,
            "shared_capacity_units_per_gpu": config.max_shared_users,
            "default_share_units_per_gpu": 1,
            "require_shared_memory": config.require_shared_memory,
            "shared_memory_reserve_mb": config.shared_memory_reserve_mb,
            "queue_search_hours": config.queue_search_hours,
            "booking_horizon_days": config.booking_horizon_days,
            "max_booking_duration_hours": config.max_booking_duration_hours,
            "booking_blackouts": [
                {"start_at": start, "end_at": end, "reason": reason}
                for start, end, reason in config.booking_blackouts
            ],
            "ledger_retention_days": config.ledger_retention_days,
            "access_mode": config.access_mode,
            "storage_transport": config.storage_transport,
            "broker_socket": (
                str(config.broker_socket) if config.broker_socket is not None else None
            ),
            "broker_uid": config.broker_uid,
            "storage_gid": config.storage_gid,
            "worker_live_guard": config.worker_live_guard,
            "worker_max_parallel": config.worker_max_parallel,
            "worker_effective_max_parallel": config.effective_worker_max_parallel,
            "worker_termination_grace_seconds": (
                config.worker_termination_grace_seconds
            ),
            "worker_recovery_grace_seconds": config.worker_recovery_grace_seconds,
            "worker_busy_exit_code": WORKER_BUSY_EXIT_CODE,
            "worker_waiting_exit_code": WORKER_WAITING_EXIT_CODE,
            "daemon_policy_exit_code": DAEMON_POLICY_EXIT_CODE,
            "job_log_retention_days": config.job_log_retention_days,
            "job_log_max_mb": config.job_log_max_mb,
            "job_log_total_max_mb": config.job_log_total_max_mb,
            "usage_retention": {
                "load_minutes": config.usage_load_window_minutes,
                "minute_days": config.usage_minute_retention_days,
                "five_minute_days": config.usage_five_minute_retention_days,
                "ten_minute_days": config.usage_ten_minute_retention_days,
                "hourly_days": config.usage_hourly_retention_days,
                "daily_days": config.usage_daily_retention_days,
                "event_days": config.usage_event_retention_days,
            },
            "monitoring": {
                "sample_interval_seconds": config.monitor_interval_seconds,
                "rollup_seconds": config.monitor_rollup_seconds,
                "writer_uid": config.monitor_uid,
                "last_sample": monitor_sample_summary(collector),
                "collector": collector,
            },
        },
        "gpu_advice": gpu_advice.as_dict(),
        "worker": worker_status,
        "reservations": [
            _public_reservation(item, actor, config.max_shared_users) for item in active
        ],
        "agent_booking": agent_booking_document(),
        "capabilities": agent_capabilities(config),
    }


def recommend_booking(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    *,
    count: int,
    duration_seconds: int,
    start_at: datetime,
    mode: Optional[str] = None,
    preferred_gpus: Optional[Sequence[int]] = None,
    excluded_gpus: Optional[Sequence[int]] = None,
    model: Optional[str] = None,
    expected_memory_mb: Optional[int] = None,
    share_units: Optional[int] = None,
    allow_queue: bool = True,
    advice: Optional[GpuAdvice] = None,
    host_cpus: Optional[int] = None,
    host_memory_mb: Optional[int] = None,
) -> dict:
    require_gpus_allowed(config, actor.uid, preferred_gpus, count)
    config = config_for_uid(config, actor.uid)
    mode = resolve_booking_mode(config, mode, share_units)
    budget = normalize_host_budget(config, host_cpus, host_memory_mb)
    requested_exclusions = excluded_gpus
    selection = apply_model_filter(
        config,
        model,
        preferred_gpus=preferred_gpus,
        excluded_gpus=excluded_gpus,
        count=count,
    )
    excluded_gpus = selection.excluded_gpus
    generated_at = utc_now()
    effective_start = (
        normalize_queue_start(start_at, generated_at, config.slot_minutes)
        if allow_queue
        else start_at
    )
    if effective_start < floor_to_slot(generated_at, config.slot_minutes):
        raise BookingError("booking start must not be before the current booking slice")
    expected_memory_mb, prepared_advice = _resolve_auto_memory_budget(
        config,
        mode,
        expected_memory_mb,
        share_units,
        preferred_gpus,
        excluded_gpus,
        advice,
        at=generated_at,
    )
    effective_share_units = _validate_recommendation_request(
        config,
        count,
        duration_seconds,
        effective_start,
        mode,
        expected_memory_mb,
        allow_queue,
        share_units,
    )
    ledger = store.load()
    validate_ledger_policy(ledger, config)
    gpu_advice = prepared_advice or build_gpu_advice(config, at=generated_at)
    allocator = _allocation_decision(
        config,
        store,
        actor,
        gpu_advice,
        count,
        duration_seconds,
        effective_start,
        mode,
        preferred_gpus,
        excluded_gpus,
        expected_memory_mb,
        effective_share_units,
    )
    duration = timedelta(seconds=duration_seconds)
    slot = find_earliest_slot(
        ledger,
        config,
        count,
        effective_start,
        duration,
        mode,
        actor.uid,
        preferred_gpus,
        allow_queue,
        allocator.order,
        allocator.scores,
        expected_memory_mb,
        gpu_advice.memory_capacities_mb,
        effective_share_units,
        excluded_gpus,
        host_budget=budget,
    )
    nearest = slot
    if slot is None and not allow_queue:
        nearest = find_earliest_slot(
            ledger,
            config,
            count,
            effective_start,
            duration,
            mode,
            actor.uid,
            preferred_gpus,
            True,
            allocator.order,
            allocator.scores,
            expected_memory_mb,
            gpu_advice.memory_capacities_mb,
            effective_share_units,
            excluded_gpus,
            host_budget=budget,
        )

    response = {
        "schema_version": AGENT_SCHEMA_VERSION,
        "kind": "recommendation",
        "generated_at": to_iso(generated_at),
        "node": stable_node_identity(),
        "request": {
            **budget,
            "count": count,
            "duration_seconds": duration_seconds,
            "start_at": to_iso(effective_start),
            "mode": mode,
            "preferred_gpus": list(preferred_gpus)
            if preferred_gpus is not None
            else None,
            "excluded_gpus": (
                list(requested_exclusions) if requested_exclusions is not None else []
            ),
            "model": selection.model,
            "expected_memory_mb_per_gpu": expected_memory_mb,
            "share_units_per_gpu": effective_share_units
            if mode == MODE_SHARED
            else None,
            "share_capacity_units_per_gpu": (
                config.max_shared_users if mode == MODE_SHARED else None
            ),
            "allow_queue": allow_queue,
        },
        "available": slot is not None,
        "recommendation": None,
        "nearest_available": _slot_dict(nearest, duration, generated_at, config.slot_minutes)
        if slot is None and nearest is not None
        else None,
        "warnings": [],
        "allocator": {
            "source": allocator.source,
            "reason": allocator.reason,
            "warning": allocator.warning,
        },
    }
    if allocator.warning:
        response["warnings"].append(allocator.warning)
    if slot is None:
        response["warnings"].append("no legal slot found for the requested semantics")
        return response

    scheduled_start, gpus = slot
    scheduled_end = booking_end(
        scheduled_start, duration, generated_at, config.slot_minutes
    )
    fake_reservation = {
        "id": "recommendation",
        "uid": actor.uid,
        "username": actor.username,
        "gpus": list(gpus),
        "mode": mode,
        "start_at": to_iso(scheduled_start),
        "end_at": to_iso(scheduled_end),
        "status": "active",
    }
    if expected_memory_mb is not None:
        fake_reservation["expected_memory_mb"] = expected_memory_mb
    if mode == MODE_SHARED:
        fake_reservation["share_units"] = effective_share_units
    projected = shared_memory_headroom_for_reservation(
        [*list_active(ledger, scheduled_start), fake_reservation],
        fake_reservation,
        gpu_advice.memory_capacities_mb,
        config.max_shared_users,
        config.shared_memory_reserve_mb,
    )
    gpu_details, confidence = _recommendation_gpu_details(
        config,
        ledger,
        gpu_advice,
        allocator,
        gpus,
        scheduled_start,
        scheduled_end,
        projected,
    )
    response["recommendation"] = {
        "gpus": list(gpus),
        "start_at": to_iso(scheduled_start),
        "end_at": to_iso(scheduled_end),
        "queued": scheduled_start > effective_start,
        "confidence": confidence,
        "gpu_details": gpu_details,
    }
    if any(item["live_status"] == "busy" for item in gpu_details):
        response["warnings"].append(
            "one or more selected GPUs are currently busy; live task end times are unknown"
        )
    if mode == MODE_SHARED and expected_memory_mb is None:
        response["warnings"].append(
            "expected memory was omitted; share-weighted memory assumptions were used where possible"
        )
    if any(item["history_sample_count"] == 0 for item in gpu_details):
        response["warnings"].append(
            "recent load history is incomplete; keep bk monitor running for better forecasts"
        )
    return response


def _allocation_decision(
    config: Config,
    store: LedgerStore,
    actor: Actor,
    advice: GpuAdvice,
    count: int,
    duration_seconds: int,
    start_at: datetime,
    mode: str,
    preferred_gpus: Optional[Sequence[int]],
    excluded_gpus: Optional[Sequence[int]],
    expected_memory_mb: Optional[int],
    share_units: int,
) -> AllocatorDecision:
    if preferred_gpus is not None:
        return AllocatorDecision(list(advice.order), dict(advice.scores), "fixed-gpu")
    return apply_external_allocator(
        config,
        store,
        actor,
        advice,
        count=count,
        duration_seconds=duration_seconds,
        start_at=start_at,
        mode=mode,
        expected_memory_mb=expected_memory_mb,
        share_units=share_units,
        excluded_gpus=excluded_gpus,
    )


def _replayed_submission(
    config: Config,
    actor: Actor,
    result: BookingResult,
    advice: Optional[GpuAdvice],
    generated_at: datetime,
) -> BookingSubmission:
    replay_advice = advice or build_gpu_advice(
        config,
        snapshots=(),
        history={},
        at=generated_at,
    )
    selected = [int(gpu) for gpu in result.reservation.get("gpus", [])]
    selected_set = set(selected)
    order = [*selected, *(gpu for gpu in range(config.gpu_count) if gpu not in selected_set)]
    allocator = AllocatorDecision(
        order,
        dict(replay_advice.scores),
        "idempotent-replay",
        reason="committed allocation reused without rerunning allocation",
    )
    return BookingSubmission(
        result,
        replay_advice,
        allocator,
        config.max_shared_users,
        _scheduled_job_worker_status(config, actor, result.reservation),
    )


def _recommendation_gpu_details(
    config: Config,
    ledger: dict,
    advice: GpuAdvice,
    allocator: AllocatorDecision,
    gpus: Sequence[int],
    start: datetime,
    end: datetime,
    projected_memory: Dict[int, int],
) -> tuple[List[dict], str]:
    snapshots = {item.index: item for item in advice.snapshots}
    pressure_scores = reservation_pressure_scores(
        ledger, gpus, start, end, config.max_shared_users
    )
    details = []
    for gpu in gpus:
        live = advice.live_states[gpu]
        history = advice.historical_loads[gpu]
        snapshot = snapshots.get(gpu)
        total_memory = (
            snapshot.memory_total_mb if snapshot and snapshot.memory_total_mb else None
        )
        details.append(
            {
                "gpu": gpu,
                "administrator_priority": config.gpu_priority_map.get(gpu, 0),
                "load_score": allocator.scores[gpu],
                "reservation_pressure_score": pressure_scores[gpu],
                "live_status": live.status,
                "live_reason": live.reason,
                "recent_predicted_load_percent": round(history.predicted_percent, 3),
                "history_sample_count": history.sample_count,
                "memory_total_mb": total_memory,
                "memory_free_now_mb": max(0, total_memory - snapshot.memory_used_mb)
                if total_memory
                else None,
                "projected_memory_headroom_mb": projected_memory.get(gpu),
            }
        )
    return details, _recommendation_confidence(details, snapshots)


def public_reservation(
    reservation: dict,
    actor: Actor,
    share_capacity_units: Optional[int] = None,
) -> dict:
    return _public_reservation(reservation, actor, share_capacity_units)


def _scheduled_job_worker_status(
    config: Config,
    actor: Actor,
    reservation: dict,
) -> Optional[dict]:
    if not isinstance(reservation.get("job"), dict):
        return None
    return inspect_worker_status(config, actor)


def booking_result_payload(
    status: str,
    submission: BookingSubmission,
    actor: Actor,
    warning: Optional[str] = None,
) -> dict:
    reservation = submission.result.reservation
    selected = []
    for gpu in reservation.get("gpus", []):
        index = int(gpu)
        live = submission.advice.live_states[index]
        historical = submission.advice.historical_loads[index]
        selected.append(
            {
                "gpu": index,
                "load_score": submission.allocator.scores[index],
                "live_status": live.status,
                "live_reason": live.reason,
                "recent_predicted_load_percent": round(historical.predicted_percent, 3),
                "history_sample_count": historical.sample_count,
            }
        )
    warnings = [warning] if warning else []
    if submission.allocator.warning:
        warnings.append(submission.allocator.warning)
    if any(item["live_status"] == "busy" for item in selected):
        warnings.append("selected GPU is currently busy; live task end time is unknown")
    worker_warning = scheduled_job_worker_warning(submission.worker_status)
    if worker_warning:
        warnings.append(worker_warning)
    return {
        "schema_version": AGENT_SCHEMA_VERSION,
        "kind": "booking_result",
        "node": stable_node_identity(),
        "status": status,
        "reservation": public_reservation(
            reservation, actor, submission.share_capacity_units
        ),
        "allocation": {"selected": selected},
        "allocator": {
            "source": submission.allocator.source,
            "reason": submission.allocator.reason,
        },
        "worker": submission.worker_status,
        "warnings": list(dict.fromkeys(warnings)),
        "unbooked_users_on_gpus": {
            str(gpu): users for gpu, users in submission.unbooked_users.items()
        },
    }


def scheduled_job_worker_warning(status: Optional[dict]) -> Optional[str]:
    if status is None:
        return None
    persistence = status.get("persistence")
    guidance = WorkerGuidance()
    if status.get("running") is True:
        if isinstance(persistence, dict) and persistence.get("logout_safe") is False:
            return (
                "worker is running but may stop after logout; for temporary use keep "
                f"`{WORKER_FOREGROUND_COMMAND}` in tmux, or ask the GPUBK administrator "
                f"(`bk info`) to run `{guidance.admin_persistence_command}`"
            )
        return None
    state = str(status.get("state", "invalid"))
    if state in {"not-seen", "stopped"}:
        return (
            f"scheduled command worker is {state}; start `{WORKER_FOREGROUND_COMMAND}` now or enable "
            "bk-worker.service, otherwise the command cannot launch. For temporary use "
            f"keep `{WORKER_FOREGROUND_COMMAND}` in tmux; for logout/reboot persistence contact the GPUBK "
            "administrator shown by `bk info`"
        )
    if state == "invalid":
        return (
            "scheduled command worker status is invalid; run `bk worker --status --json` "
            "and repair the private job directory before relying on automatic launch"
        )
    if state == "other-instance":
        return (
            "scheduled command worker serves another data directory; start or restart "
            "it with this BK_DATA_DIR before relying on automatic launch"
        )
    if state == "unverified":
        return (
            "scheduled command worker identity is unverified; restart it with the current "
            "GPUBK version before relying on automatic launch"
        )
    return (
        f"scheduled command worker status is {state}; verify `bk worker --status --json` "
        "before relying on automatic launch"
    )


def _public_reservation(
    reservation: dict,
    actor: Actor,
    share_capacity_units: Optional[int] = None,
) -> dict:
    job = reservation.get("job")
    share_units = (
        reservation_share_units(reservation, max(1, share_capacity_units or 1))
        if reservation.get("mode") == MODE_SHARED
        else None
    )
    mine = int(reservation.get("uid", -1)) == actor.uid
    cancellation = reservation.get("cancel_operation")
    return {
        **{
            key: reservation[key]
            for key in ("host_cpus", "host_memory_mb", "label")
            if key in reservation
        },
        "id": reservation.get("id"),
        "short_id": str(reservation.get("id", ""))[:8],
        "uid": reservation.get("uid"),
        "username": reservation.get("username"),
        "mine": mine,
        "gpus": list(reservation.get("gpus", [])),
        "mode": reservation.get("mode"),
        "start_at": reservation.get("start_at"),
        "end_at": reservation.get("end_at"),
        "status": reservation.get("status"),
        "expected_memory_mb_per_gpu": reservation.get("expected_memory_mb"),
        "share_units_per_gpu": share_units,
        "share_capacity_units_per_gpu": (
            share_capacity_units if reservation.get("mode") == MODE_SHARED else None
        ),
        "edit_count": len(reservation.get("edit_operations", [])) if mine else None,
        "cancellation": (
            {
                "at": cancellation.get("at"),
                "kind": cancellation.get("kind"),
                "reason": cancellation.get("reason"),
                "actor_username": cancellation.get("actor_username"),
            }
            if mine and isinstance(cancellation, dict)
            else None
        ),
        "job": (
            {
                "status": job.get("status"),
                "summary": job.get("summary", "legacy/private command"),
                "launch_guard_state": job.get("launch_guard_state"),
                "message": job.get("message"),
                "waiting_since": job.get("waiting_since"),
                "recovery_state": job.get("recovery_state"),
                "recovered_at": job.get("recovered_at"),
            }
            if isinstance(job, dict)
            else None
        ),
    }


def _resolve_auto_memory_budget(
    config: Config,
    mode: str,
    expected_memory_mb: Optional[int],
    share_units: Optional[int],
    preferred_gpus: Optional[Sequence[int]],
    excluded_gpus: Optional[Sequence[int]],
    advice: Optional[GpuAdvice],
    *,
    at: Optional[datetime] = None,
) -> tuple[Optional[int], Optional[GpuAdvice]]:
    if (
        mode != MODE_SHARED
        or expected_memory_mb is not None
        or not config.require_shared_memory
    ):
        return expected_memory_mb, advice
    try:
        units = normalize_share_units(share_units, config.max_shared_users)
    except (TypeError, ValueError) as exc:
        raise BookingError(str(exc)) from exc
    gpu_advice = advice or build_gpu_advice(config, at=at)
    excluded = {int(gpu) for gpu in excluded_gpus or ()}
    candidates = (
        [int(gpu) for gpu in preferred_gpus]
        if preferred_gpus is not None
        else [gpu for gpu in config.enabled_gpus if gpu not in excluded]
    )
    capacities = gpu_advice.memory_capacities_mb
    missing = [gpu for gpu in candidates if capacities.get(gpu, 0) <= 0]
    if not candidates or missing:
        detail = f" for GPU(s) {','.join(map(str, missing))}" if missing else ""
        raise BookingError(
            "automatic expected VRAM requires GPU memory telemetry"
            f"{detail}; enter a per-GPU value such as 12g"
        )
    usable = min(
        max(0, capacities[gpu] - config.shared_memory_reserve_mb)
        for gpu in candidates
    )
    if usable <= 0:
        raise BookingError(
            "automatic expected VRAM has no usable memory after the administrator reserve; "
            "enter a per-GPU value explicitly"
        )
    return (
        inferred_share_memory_mb(usable, config.max_shared_users, units),
        gpu_advice,
    )


def _validate_recommendation_request(
    config: Config,
    count: int,
    duration_seconds: int,
    start_at: datetime,
    mode: str,
    expected_memory_mb: Optional[int],
    allow_queue: bool,
    share_units: Optional[int],
) -> int:
    if mode not in {MODE_SHARED, MODE_EXCLUSIVE}:
        raise BookingError(f"unsupported booking mode: {mode}")
    if count < 1 or count > config.gpu_count:
        raise BookingError(f"GPU count must be between 1 and {config.gpu_count}")
    if duration_seconds <= 0 or duration_seconds % config.slot_seconds:
        raise BookingError(
            f"duration must be a positive multiple of {config.slot_minutes} minutes"
        )
    if expected_memory_mb is not None and expected_memory_mb <= 0:
        raise BookingError("expected GPU memory must be positive")
    if (
        mode == MODE_SHARED
        and config.require_shared_memory
        and expected_memory_mb is None
    ):
        raise BookingError("shared reservations require an explicit or automatic VRAM budget")
    if mode == MODE_EXCLUSIVE:
        if share_units is not None:
            raise BookingError("shared slots apply only to shared reservations")
        normalized_share_units = config.max_shared_users
    else:
        try:
            normalized_share_units = normalize_share_units(
                share_units, config.max_shared_users
            )
        except (TypeError, ValueError) as exc:
            raise BookingError(str(exc)) from exc
    if not allow_queue and not is_slot_aligned(start_at, config.slot_minutes):
        raise BookingError(
            f"exact start time must align to a {slot_phrase(config.slot_minutes)} boundary"
        )
    return normalized_share_units


def _slot_dict(
    slot, duration: timedelta, now: datetime, slot_minutes: int
) -> Optional[dict]:
    if slot is None:
        return None
    start, gpus = slot
    return {
        "gpus": list(gpus),
        "start_at": to_iso(start),
        "end_at": to_iso(booking_end(start, duration, now, slot_minutes)),
    }


def _reservation_datetime(reservation: dict, key: str) -> datetime:
    value = reservation.get(key)
    if not isinstance(value, str):
        raise BookingError(f"reservation has invalid {key}")
    return parse_iso(value)


def _optional_int(value: object) -> Optional[int]:
    return int(value) if value is not None else None


def _recommendation_confidence(
    gpu_details: List[dict], snapshots: Dict[int, object]
) -> str:
    if not gpu_details:
        return "low"
    telemetry_known = all(
        getattr(snapshots.get(item["gpu"]), "source", "none") != "none"
        for item in gpu_details
    )
    history_known = all(item["history_sample_count"] > 0 for item in gpu_details)
    if telemetry_known and history_known:
        return "high"
    if telemetry_known or history_known:
        return "medium"
    return "low"
