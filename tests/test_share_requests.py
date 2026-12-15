import contextlib
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from bk import share_requests
from bk.advisor import build_gpu_advice
from bk.config import Config
from bk.gpu import GpuSnapshot
from bk.ledger_schema import validate_ledger_document
from bk.models import (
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
    EditRequest,
)
from bk.scheduler import add_booking, edit_booking, find_policy_violations, mode_in_slot
from bk.service import submit_booking, submit_request_cancellation
from bk.storage import LedgerStore
from bk.timeparse import parse_iso, to_iso, utc_now
from bk.worker import cleanup_job_specs, job_spec_path


def ceil_5m(value):
    timestamp = int(value.timestamp())
    remainder = timestamp % 300
    if remainder:
        timestamp += 300 - remainder
    return datetime.fromtimestamp(timestamp, value.tzinfo)


def minutes(value):
    return timedelta(minutes=value)


class ShareRequestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(data_dir=Path(self.tmp.name), gpu_count=2)
        self.store = LedgerStore(self.config.data_dir)
        self.start = ceil_5m(utc_now() + timedelta(days=1))

    def tearDown(self):
        self.tmp.cleanup()

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def actor(uid):
        return Actor(uid=uid, username=f"user{uid}")

    @contextlib.contextmanager
    def clock(self, now):
        with mock.patch("bk.scheduler.utc_now", return_value=now), mock.patch(
            "bk.share_requests.utc_now", return_value=now
        ):
            yield

    def book(self, uid, mode, *, offset=0, duration=60, gpus=None, count=1):
        return add_booking(
            self.store,
            self.config,
            BookingRequest(
                actor=self.actor(uid),
                count=count,
                duration_seconds=duration * 60,
                start_at=self.start + minutes(offset),
                mode=mode,
                preferred_gpus=gpus,
            ),
        )

    def edit(self, uid, reservation_id, **kwargs):
        return edit_booking(
            self.store,
            self.config,
            EditRequest(actor=self.actor(uid), reservation_id=reservation_id, **kwargs),
        )

    def accept(self, uid, request_id):
        return share_requests.respond_to_request(
            self.store, self.config, self.actor(uid), request_id, accept=True
        )

    def decline(self, uid, request_id):
        return share_requests.respond_to_request(
            self.store, self.config, self.actor(uid), request_id, accept=False
        )

    def cancel(self, uid, request_id):
        return share_requests.cancel_request(
            self.store, self.config, self.actor(uid), request_id
        )

    def record(self, reservation_id):
        for item in self.store.load()["reservations"]:
            if item["id"] == reservation_id:
                return item
        raise AssertionError(f"reservation {reservation_id} missing")

    def stored_request(self, request_id):
        for item in self.store.load()["share_requests"]:
            if item["id"] == request_id:
                return item
        raise AssertionError(f"request {request_id} missing")

    def active(self, uid=None):
        return [
            item
            for item in self.store.load()["reservations"]
            if item["status"] == STATUS_ACTIVE and (uid is None or item["uid"] == uid)
        ]

    def assert_ledger_valid(self):
        validate_ledger_document(self.store.load())

    def assert_free_of_others(self, mine, window_start, window_end):
        for item in self.active():
            if item["id"] == mine["id"] or not set(item["gpus"]) & set(mine["gpus"]):
                continue
            overlaps = parse_iso(item["start_at"]) < window_end and parse_iso(
                item["end_at"]
            ) > window_start
            self.assertFalse(overlaps, f"{item['id']} still overlaps the exclusive window")

    # -- share requests --------------------------------------------------

    def test_unlimited_shared_reservations_book_directly(self):
        config = Config(data_dir=self.config.data_dir, gpu_count=1)
        for uid in range(1001, 1006):
            result = add_booking(
                self.store,
                config,
                BookingRequest(
                    actor=self.actor(uid),
                    count=1,
                    duration_seconds=3600,
                    start_at=self.start,
                    mode=MODE_SHARED,
                ),
            )
            self.assertTrue(result.created)
            self.assertIsNone(result.request)
        self.assertEqual(len(self.active()), 5)
        self.assertEqual(self.store.load()["share_requests"], [])

    def test_share_request_accepted_by_the_only_holder(self):
        holder = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        result = self.book(1002, MODE_SHARED, gpus=[0])
        self.assertFalse(result.created)
        request = result.request
        self.assertEqual(request["status"], REQUEST_PENDING)
        self.assertEqual(request["kind"], REQUEST_SHARE)
        self.assertEqual(
            [item["uid"] for item in request["required_consenters"]], [1001]
        )
        self.assertEqual(request["target_reservation_ids"], [holder["id"]])
        self.assertEqual(self.active(1002), [])

        accepted = self.accept(1001, request["id"])

        self.assertEqual(accepted["status"], REQUEST_ACCEPTED)
        self.assertIsNotNone(accepted["decided_at"])
        self.assertEqual(self.record(holder["id"])["mode"], MODE_SHARED)
        mine = self.active(1002)
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["mode"], MODE_SHARED)
        self.assertEqual(mine[0]["gpus"], [0])
        self.assertEqual(mine[0]["from_request"], request["id"])
        self.assertIn(mine[0]["id"], accepted["result_reservation_ids"])
        self.assertEqual(self.stored_request(request["id"])["status"], REQUEST_ACCEPTED)
        self.assert_ledger_valid()

    def test_share_request_waits_for_every_holder(self):
        first = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        second = self.book(1002, MODE_EXCLUSIVE, gpus=[1]).reservation
        request = self.book(1003, MODE_SHARED, count=2).request
        self.assertEqual(
            sorted(item["uid"] for item in request["required_consenters"]), [1001, 1002]
        )

        partial = self.accept(1001, request["id"])
        self.assertEqual(partial["status"], REQUEST_PENDING)
        self.assertEqual(self.record(first["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.active(1003), [])

        done = self.accept(1002, request["id"])
        self.assertEqual(done["status"], REQUEST_ACCEPTED)
        self.assertEqual(self.record(first["id"])["mode"], MODE_SHARED)
        self.assertEqual(self.record(second["id"])["mode"], MODE_SHARED)
        mine = self.active(1003)
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["gpus"], [0, 1])
        self.assert_ledger_valid()

    def test_decline_voids_the_request_and_changes_nothing(self):
        first = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        second = self.book(1002, MODE_EXCLUSIVE, gpus=[1]).reservation
        request = self.book(1003, MODE_SHARED, count=2).request
        self.accept(1001, request["id"])

        declined = self.decline(1002, request["id"])

        self.assertEqual(declined["status"], REQUEST_DECLINED)
        self.assertEqual(self.record(first["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.record(second["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.active(1003), [])
        with self.assertRaisesRegex(BookingError, "already declined"):
            self.accept(1001, request["id"])

    def test_pending_request_expires_after_the_ttl(self):
        holder = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        created_at = utc_now()
        request = self.book(1002, MODE_SHARED, gpus=[0]).request
        ttl = timedelta(minutes=self.config.share_request_ttl_minutes)
        self.assertLess(
            abs(parse_iso(request["expires_at"]) - (created_at + ttl)), minutes(1)
        )
        late = parse_iso(request["expires_at"]) + minutes(1)

        self.assertEqual(
            share_requests.effective_status(request, late), REQUEST_EXPIRED
        )
        self.assertEqual(
            share_requests.effective_status(request, late - minutes(5)), REQUEST_PENDING
        )
        with self.clock(late):
            with self.assertRaisesRegex(BookingError, "already expired"):
                self.accept(1001, request["id"])
            # Any committed write maintains the ledger and stores the expiry.
            self.book(1004, MODE_SHARED, offset=300, gpus=[1])
        stored = self.stored_request(request["id"])
        self.assertEqual(stored["status"], REQUEST_EXPIRED)
        self.assertIsNotNone(stored["decided_at"])
        self.assertEqual(self.record(holder["id"])["mode"], MODE_EXCLUSIVE)

        ledger = {"share_requests": [dict(request)]}
        changed, logs = share_requests.maintain_requests(ledger, late, 30)
        self.assertTrue(changed)
        self.assertEqual(ledger["share_requests"][0]["status"], REQUEST_EXPIRED)
        self.assertEqual({item["action"] for item in logs}, {"request-expire"})

    def test_cancel_and_accept_permissions(self):
        holder = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        request = self.book(1002, MODE_SHARED, gpus=[0]).request

        with self.assertRaisesRegex(BookingError, "request not found"):
            self.cancel(1001, request["id"])
        with self.assertRaisesRegex(BookingError, "request not found"):
            self.accept(1003, request["id"])
        with self.assertRaisesRegex(BookingError, "request not found"):
            self.accept(1002, request["id"])

        cancelled = self.cancel(1002, request["id"])
        self.assertEqual(cancelled["status"], REQUEST_CANCELLED)
        with self.assertRaisesRegex(BookingError, "already cancelled"):
            self.accept(1001, request["id"])
        self.assertEqual(self.record(holder["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.active(1002), [])

    def test_duplicate_pending_request_is_refused(self):
        self.book(1001, MODE_EXCLUSIVE, gpus=[0])
        first = self.book(1002, MODE_SHARED, gpus=[0]).request
        with self.assertRaisesRegex(BookingError, "already pending"):
            self.book(1002, MODE_SHARED, gpus=[0])
        self.assertEqual(len(self.store.load()["share_requests"]), 1)
        self.cancel(1002, first["id"])
        self.assertEqual(self.book(1002, MODE_SHARED, gpus=[0]).request["status"], REQUEST_PENDING)

    def test_request_is_void_when_a_target_changed_before_the_last_consent(self):
        first = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        second = self.book(1002, MODE_EXCLUSIVE, gpus=[1]).reservation
        request = self.book(1003, MODE_SHARED, count=2).request
        self.accept(1001, request["id"])
        self.edit(1002, second["id"], duration_seconds=30 * 60)

        voided = self.accept(1002, request["id"])

        self.assertEqual(voided["status"], REQUEST_VOID)
        self.assertIn("changed after the request was made", voided["reason"])
        self.assertEqual(self.record(first["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.record(second["id"])["mode"], MODE_EXCLUSIVE)
        self.assertEqual(self.active(1003), [])
        self.assertEqual(self.stored_request(request["id"])["status"], REQUEST_VOID)

    # -- mode switches ---------------------------------------------------

    def test_started_exclusive_reservation_can_switch_to_shared_and_back(self):
        reservation = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        with self.clock(self.start + minutes(7)):
            shared = self.edit(1001, reservation["id"], mode=MODE_SHARED)
            self.assertTrue(shared.created)
            self.assertEqual(shared.reservation["mode"], MODE_SHARED)
            self.assertEqual(self.record(reservation["id"])["mode"], MODE_SHARED)
            self.assertEqual(len(self.record(reservation["id"])["edit_operations"]), 1)

            exclusive = self.edit(1001, reservation["id"], mode=MODE_EXCLUSIVE)
            self.assertIsNone(exclusive.request)
            self.assertEqual(self.record(reservation["id"])["mode"], MODE_EXCLUSIVE)
        self.assert_ledger_valid()

    def test_switch_to_exclusive_ignores_sharers_outside_the_window(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0], duration=60).reservation
        self.book(1002, MODE_SHARED, gpus=[0], offset=120)
        result = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE)
        self.assertIsNone(result.request)
        self.assertEqual(self.record(mine["id"])["mode"], MODE_EXCLUSIVE)

    def switch_with_other(self, other_offset, other_duration, *, mine_offset=0, mine_duration=60):
        mine = self.book(
            1001, MODE_SHARED, gpus=[0], offset=mine_offset, duration=mine_duration
        ).reservation
        other = self.book(
            1002, MODE_SHARED, gpus=[0], offset=other_offset, duration=other_duration
        ).reservation
        result = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE)
        self.assertFalse(result.created)
        self.assertEqual(result.request["kind"], REQUEST_EXCLUSIVE)
        self.assertEqual(result.request["status"], REQUEST_PENDING)
        self.assertEqual(
            [item["uid"] for item in result.request["required_consenters"]], [1002]
        )
        self.assertEqual(self.record(mine["id"])["mode"], MODE_SHARED)
        return mine, other, result.request

    def test_exclusive_request_releases_a_started_reservation_now(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0]).reservation
        other = self.book(1002, MODE_SHARED, gpus=[0]).reservation
        with self.clock(self.start + minutes(7)):
            request = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE).request
            window_start = parse_iso(request["start_at"])
            self.assertEqual(window_start, self.start + minutes(10))
            accepted = self.accept(1002, request["id"])
        self.assertEqual(accepted["status"], REQUEST_ACCEPTED)
        released = self.record(other["id"])
        self.assertEqual(released["status"], STATUS_ACTIVE)
        self.assertEqual(parse_iso(released["end_at"]), window_start)
        self.assertTrue(released["notifications"])
        final = self.record(mine["id"])
        self.assertEqual(final["mode"], MODE_EXCLUSIVE)
        self.assert_free_of_others(final, window_start, parse_iso(final["end_at"]))
        self.assert_ledger_valid()

    def test_exclusive_request_cancels_a_future_reservation_inside_the_window(self):
        mine, other, request = self.switch_with_other(20, 20)
        self.accept(1002, request["id"])
        released = self.record(other["id"])
        self.assertEqual(released["status"], STATUS_CANCELLED)
        self.assertEqual(released["cancel_operation"]["kind"], share_requests.RELEASED_CANCEL_KIND)
        final = self.record(mine["id"])
        self.assertEqual(final["mode"], MODE_EXCLUSIVE)
        self.assert_free_of_others(final, parse_iso(final["start_at"]), parse_iso(final["end_at"]))
        self.assert_ledger_valid()

    def test_exclusive_request_trims_a_reservation_sticking_out_one_side(self):
        mine, other, request = self.switch_with_other(30, 60)
        self.accept(1002, request["id"])
        trimmed = self.record(other["id"])
        self.assertEqual(trimmed["status"], STATUS_ACTIVE)
        self.assertEqual(parse_iso(trimmed["start_at"]), self.start + minutes(60))
        self.assertEqual(parse_iso(trimmed["end_at"]), self.start + minutes(90))
        final = self.record(mine["id"])
        self.assertEqual(final["mode"], MODE_EXCLUSIVE)
        self.assert_free_of_others(final, parse_iso(final["start_at"]), parse_iso(final["end_at"]))
        self.assert_ledger_valid()

    def test_exclusive_request_splits_a_reservation_covering_both_sides(self):
        mine, other, request = self.switch_with_other(0, 90, mine_offset=30, mine_duration=30)
        self.accept(1002, request["id"])
        pieces = sorted(self.active(1002), key=lambda item: item["start_at"])
        self.assertEqual(len(pieces), 2)
        self.assertEqual(
            [(parse_iso(p["start_at"]), parse_iso(p["end_at"])) for p in pieces],
            [
                (self.start, self.start + minutes(30)),
                (self.start + minutes(60), self.start + minutes(90)),
            ],
        )
        self.assertEqual(
            sorted(p["id"] for p in pieces if p.get("split_from") == other["id"]),
            [p["id"] for p in pieces if p["id"] != other["id"]],
        )
        self.assertTrue(self.record(other["id"])["edit_operations"])
        final = self.record(mine["id"])
        self.assertEqual(final["mode"], MODE_EXCLUSIVE)
        self.assert_free_of_others(final, parse_iso(final["start_at"]), parse_iso(final["end_at"]))
        self.assert_ledger_valid()

    def test_one_user_with_several_reservations_gives_one_consent(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0], duration=120).reservation
        first = self.book(1002, MODE_SHARED, gpus=[0], offset=0, duration=30).reservation
        second = self.book(1002, MODE_SHARED, gpus=[0], offset=60, duration=30).reservation
        request = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE).request
        self.assertEqual(len(request["target_reservation_ids"]), 2)
        self.assertEqual(len(request["required_consenters"]), 1)

        accepted = self.accept(1002, request["id"])

        self.assertEqual(accepted["status"], REQUEST_ACCEPTED)
        self.assertEqual(self.record(first["id"])["status"], STATUS_CANCELLED)
        self.assertEqual(self.record(second["id"])["status"], STATUS_CANCELLED)

    # -- multi-GPU splits ------------------------------------------------

    def test_share_request_splits_a_multi_gpu_holder(self):
        holder = self.book(1001, MODE_EXCLUSIVE, count=2).reservation
        self.assertEqual(holder["gpus"], [0, 1])
        request = self.book(1002, MODE_SHARED, gpus=[0]).request
        self.accept(1001, request["id"])

        kept = self.record(holder["id"])
        self.assertEqual(kept["gpus"], [1])
        self.assertEqual(kept["mode"], MODE_EXCLUSIVE)
        self.assertTrue(kept["edit_operations"])
        moved = [item for item in self.active(1001) if item.get("split_from") == holder["id"]]
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]["gpus"], [0])
        self.assertEqual(moved[0]["mode"], MODE_SHARED)
        self.assertTrue(moved[0]["edit_operations"])
        self.assertEqual(self.active(1002)[0]["gpus"], [0])
        self.assert_ledger_valid()

    def test_exclusive_request_splits_a_multi_gpu_requester(self):
        mine = self.book(1001, MODE_SHARED, count=2).reservation
        self.book(1002, MODE_SHARED, gpus=[0])
        request = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE, preferred_gpus=[0]).request
        self.assertEqual(request["gpus"], [0])
        self.accept(1002, request["id"])

        kept = self.record(mine["id"])
        self.assertEqual(kept["gpus"], [1])
        self.assertEqual(kept["mode"], MODE_SHARED)
        exclusive = [item for item in self.active(1001) if item.get("split_from") == mine["id"]]
        self.assertEqual(len(exclusive), 1)
        self.assertEqual(exclusive[0]["gpus"], [0])
        self.assertEqual(exclusive[0]["mode"], MODE_EXCLUSIVE)
        self.assertTrue(exclusive[0]["edit_operations"])
        self.assertEqual(self.active(1002), [])
        self.assert_ledger_valid()

    # -- audit log and schema ---------------------------------------------

    def test_audit_log_records_the_request_for_both_parties(self):
        self.book(1001, MODE_EXCLUSIVE, gpus=[0])
        request = self.book(1002, MODE_SHARED, gpus=[0]).request
        requester_logs = self.store.recent_logs(1002, 50)
        holder_logs = self.store.recent_logs(1001, 50)
        self.assertIn(
            ("request-create", request["id"]),
            [(item["action"], item["request_id"]) for item in requester_logs],
        )
        self.assertIn(
            ("request-incoming", request["id"]),
            [(item["action"], item["request_id"]) for item in holder_logs],
        )

        self.accept(1001, request["id"])

        for uid, expected in ((1001, "request-accept"), (1002, "request-apply")):
            actions = [
                item["action"]
                for item in self.store.recent_logs(uid, 50)
                if item["request_id"] == request["id"]
            ]
            self.assertIn(expected, actions)

    def test_ledger_with_a_request_validates_and_a_bad_status_is_rejected(self):
        self.book(1001, MODE_EXCLUSIVE, gpus=[0])
        self.book(1002, MODE_SHARED, gpus=[0])
        ledger = self.store.load()
        self.assertEqual(len(ledger["share_requests"]), 1)
        validate_ledger_document(ledger)

        ledger["share_requests"][0]["status"] = "bogus"
        with self.assertRaisesRegex(ValueError, "status"):
            validate_ledger_document(ledger)

    # -- review fixes ----------------------------------------------------

    def test_exclusive_switch_records_when_it_took_effect(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0]).reservation
        other = self.book(1002, MODE_SHARED, gpus=[0]).reservation
        now = self.start + minutes(7)
        with self.clock(now):
            request = self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE).request
            self.accept(1002, request["id"])
            ledger = self.store.load()
        final = self.record(mine["id"])
        switched = self.start + minutes(10)
        self.assertEqual(final["exclusive_from"], to_iso(switched))
        self.assertEqual(parse_iso(self.record(other["id"])["end_at"]), switched)
        # The released sharer runs until the slot boundary: not a violation.
        self.assertEqual(find_policy_violations(ledger, now), [])
        self.assertEqual(mode_in_slot(final, switched), MODE_SHARED)
        self.assertEqual(mode_in_slot(final, switched + minutes(5)), MODE_EXCLUSIVE)
        self.assert_ledger_valid()

    def test_overlap_before_exclusive_from_is_not_reported_but_after_is(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0]).reservation
        other = self.book(1002, MODE_SHARED, gpus=[0], duration=30).reservation
        ledger = self.store.load()
        for item in ledger["reservations"]:
            if item["id"] == mine["id"]:
                item["mode"] = MODE_EXCLUSIVE
                item["exclusive_from"] = to_iso(self.start + minutes(10))
        issues = find_policy_violations(ledger, self.start)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]["start_at"], to_iso(self.start + minutes(10)))
        self.assertEqual(issues[0]["end_at"], other["end_at"])

    def test_direct_switch_sets_and_shared_switch_clears_exclusive_from(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0]).reservation
        with self.clock(self.start + minutes(7)):
            self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE)
            self.assertEqual(
                self.record(mine["id"])["exclusive_from"], to_iso(self.start + minutes(10))
            )
            self.assert_ledger_valid()
            self.edit(1001, mine["id"], mode=MODE_SHARED)
        self.assertNotIn("exclusive_from", self.record(mine["id"]))

    def test_exclusive_from_requires_exclusive_mode_in_the_ledger(self):
        self.book(1001, MODE_SHARED, gpus=[0])
        ledger = self.store.load()
        ledger["reservations"][0]["exclusive_from"] = to_iso(self.start)
        with self.assertRaisesRegex(ValueError, "exclusive_from"):
            validate_ledger_document(ledger)

    def test_apply_share_is_void_when_the_host_budget_no_longer_fits(self):
        self.config = Config(
            data_dir=Path(self.tmp.name),
            gpu_count=2,
            host_cpu_capacity=4,
            default_host_cpus=1,
        )

        def booking(uid, gpus, cpus):
            return add_booking(
                self.store,
                self.config,
                BookingRequest(
                    actor=self.actor(uid),
                    count=1,
                    duration_seconds=3600,
                    start_at=self.start,
                    mode=MODE_EXCLUSIVE if uid == 1001 else MODE_SHARED,
                    preferred_gpus=gpus,
                    host_cpus=cpus,
                ),
            )

        booking(1001, [0], 1)
        request = booking(1002, [0], 2).request
        self.assertIsNotNone(request)
        booking(1003, [1], 3)  # 1 + 3 fits; with the pending 2 it no longer does.
        accepted = self.accept(1001, request["id"])
        self.assertEqual(accepted["status"], REQUEST_VOID)
        self.assertIn("host_cpus", accepted["reason"])
        self.assertEqual([item["uid"] for item in self.active(1002)], [])

    def test_exclusive_request_is_refused_up_front_when_it_could_only_void(self):
        mine = self.book(1001, MODE_SHARED, gpus=[0], offset=20, duration=20).reservation
        other = add_booking(
            self.store,
            self.config,
            BookingRequest(
                actor=self.actor(1002),
                count=1,
                duration_seconds=3600,
                start_at=self.start,
                mode=MODE_SHARED,
                preferred_gpus=[0],
                job_spec_id="11111111-1111-4111-8111-111111111111",
                job_digest="a" * 64,
                job_summary="job",
            ),
        ).reservation
        with self.assertRaisesRegex(BookingError, "carries a scheduled command"):
            self.edit(1001, mine["id"], mode=MODE_EXCLUSIVE)
        self.assertEqual(self.store.load()["share_requests"], [])
        self.assertEqual(self.record(other["id"])["status"], STATUS_ACTIVE)

    def test_expiry_is_written_to_the_audit_log(self):
        self.book(1001, MODE_EXCLUSIVE, gpus=[0])
        request = self.book(1002, MODE_SHARED, gpus=[0]).request
        late = parse_iso(request["expires_at"]) + minutes(1)
        with self.clock(late):
            self.book(1004, MODE_SHARED, offset=300, gpus=[1])
        for uid in (1001, 1002):
            actions = [
                item["action"]
                for item in self.store.recent_logs(uid, 50)
                if item.get("request_id") == request["id"]
            ]
            self.assertIn("request-expire", actions)

    def test_retrying_a_subset_switch_to_shared_replays_the_result(self):
        mine = self.book(1001, MODE_EXCLUSIVE, count=2, gpus=[0, 1]).reservation
        first = self.edit(
            1001, mine["id"], mode=MODE_SHARED, preferred_gpus=[0], op_id="switch-1"
        )
        self.assertTrue(first.created)
        again = self.edit(
            1001, mine["id"], mode=MODE_SHARED, preferred_gpus=[0], op_id="switch-1"
        )
        self.assertFalse(again.created)
        self.assertEqual(again.reservation["id"], first.reservation["id"])
        with self.assertRaisesRegex(BookingError, "different write"):
            self.edit(
                1001, mine["id"], mode=MODE_SHARED, preferred_gpus=[1], op_id="switch-1"
            )

    def test_error_while_applying_closes_the_request_as_void(self):
        holder = self.book(1001, MODE_EXCLUSIVE, gpus=[0]).reservation
        request = self.book(1002, MODE_SHARED, gpus=[0]).request
        with mock.patch(
            "bk.share_requests._apply_share",
            side_effect=BookingError("edit history limit reached"),
        ):
            closed = self.accept(1001, request["id"])
        self.assertEqual(closed["status"], REQUEST_VOID)
        self.assertIn("edit history limit", closed["reason"])
        self.assertEqual(self.stored_request(request["id"])["status"], REQUEST_VOID)
        self.assertEqual(self.record(holder["id"])["mode"], MODE_EXCLUSIVE)
        actions = [
            item["action"]
            for item in self.store.recent_logs(1002, 50)
            if item.get("request_id") == request["id"]
        ]
        self.assertIn("request-void", actions)


class ShareRequestJobSpecTests(unittest.TestCase):
    """A booking with a scheduled command keeps its private spec while a request waits."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(
            data_dir=Path(self.tmp.name),
            gpu_count=1,
            job_log_dir=Path(self.tmp.name) / "jobs",
        )
        self.store = LedgerStore(self.config.data_dir)
        self.start = ceil_5m(utc_now() + timedelta(days=1))
        self.me = Actor(os.getuid(), "me")
        self.holder = Actor(os.getuid() + 1, "holder")
        self.advice = build_gpu_advice(
            self.config,
            snapshots=[
                GpuSnapshot(0, "idle", memory_used_mb=0, memory_total_mb=24000, source="simulation")
            ],
            history={},
            at=utc_now(),
        )
        add_booking(
            self.store,
            self.config,
            BookingRequest(
                actor=self.holder,
                count=1,
                duration_seconds=3600,
                start_at=self.start,
                mode=MODE_EXCLUSIVE,
            ),
        )
        submission = submit_booking(
            self.config,
            self.store,
            self.me,
            count=1,
            duration_seconds=1800,
            start_at=self.start,
            mode=MODE_SHARED,
            command_argv=[sys.executable, "-c", "pass"],
            working_directory=self.tmp.name,
            allow_queue=False,
            advice=self.advice,
        )
        self.request = submission.result.request
        self.spec_id = self.request["reservation"]["job"]["spec_id"]

    def tearDown(self):
        self.tmp.cleanup()

    def spec_exists(self):
        return job_spec_path(self.config, self.spec_id).exists()

    def test_spec_survives_while_the_request_is_pending_and_the_accept_uses_it(self):
        self.assertEqual(self.request["status"], REQUEST_PENDING)
        self.assertTrue(self.spec_exists())
        cleanup_job_specs(self.config, self.store, self.me, orphan_grace_seconds=0)
        self.assertTrue(self.spec_exists())

        accepted = share_requests.respond_to_request(
            self.store, self.config, self.holder, self.request["id"], accept=True
        )
        self.assertEqual(accepted["status"], REQUEST_ACCEPTED)
        created = [
            item for item in self.store.load()["reservations"] if item["uid"] == self.me.uid
        ]
        self.assertEqual(created[0]["job"]["spec_id"], self.spec_id)
        self.assertTrue(self.spec_exists())

    def test_spec_is_deleted_when_the_requester_cancels(self):
        submit_request_cancellation(self.config, self.store, self.me, self.request["id"])
        self.assertFalse(self.spec_exists())

    def test_spec_is_swept_once_the_request_closes_unapplied(self):
        declined = share_requests.respond_to_request(
            self.store, self.config, self.holder, self.request["id"], accept=False
        )
        self.assertEqual(declined["status"], REQUEST_DECLINED)
        self.assertTrue(self.spec_exists())
        cleanup_job_specs(self.config, self.store, self.me, orphan_grace_seconds=0)
        self.assertFalse(self.spec_exists())


if __name__ == "__main__":
    unittest.main()


class RequestSummaryTests(unittest.TestCase):
    def view(self, kind):
        return {
            "short_id": "abcd1234", "kind": kind, "gpus": [3], "status": "pending",
            "start_at": "2026-01-05T15:00:00Z", "end_at": "2026-01-05T16:00:00Z",
            "expires_at": "2026-01-05T15:30:00Z", "requester": {"username": "alice"},
            "waiting_on": [{"username": "bob"}], "incoming": True, "my_response": "pending",
        }

    def test_incoming_lines_say_what_the_requester_wants(self):
        self.assertIn("alice asks to share GPU 3", share_requests.request_summary(self.view("share")))
        self.assertIn("alice asks to use GPU 3 alone", share_requests.request_summary(self.view("exclusive")))

    def test_closed_incoming_request_is_not_shown_as_waiting(self):
        view = {**self.view("share"), "status": "declined"}
        line = share_requests.request_summary(view)
        self.assertNotIn("bk accept", line)
        self.assertIn("declined", line)
