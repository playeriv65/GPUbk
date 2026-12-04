import json
import tempfile
import threading
import time
import unittest
from unittest import mock
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bk.config import Config
from bk.gpu import GpuProcessSnapshot, GpuSnapshot
from bk.monitor import UsageAuditStore, UsageMonitor, _ledger_stamp, _wait_for_sample
from bk.usage_api import UsageQueryService
from bk.storage import LedgerStore
from bk.timeparse import to_iso

T0 = datetime(2030, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
INTERVAL = 60


def at(minutes, seconds=0):
    return T0 + timedelta(minutes=minutes, seconds=seconds)


def booking(rid, user, uid, gpu, start, end, status="active", **extra):
    return {
        "id": rid, "op_id": rid, "uid": uid, "username": user, "gpus": [gpu], "mode": "shared",
        "start_at": to_iso(start), "end_at": to_iso(end), "status": status,
        "created_at": to_iso(start), "updated_at": to_iso(start), **extra,
    }


class Harness:
    """A monitor over fake GPUs; the ledger and the processes are set per step."""

    def __init__(self, tmp, interval=INTERVAL):
        self.data_dir = Path(tmp)
        self.config = Config(data_dir=self.data_dir, gpu_count=2, monitor_interval_seconds=interval,
                             monitor_rollup_seconds=interval)
        self.reservations = []
        self.processes = {}  # gpu -> [(uid, name)]
        self.interval = interval
        self.build()

    def build(self):
        self.monitor = UsageMonitor(
            self.config, LedgerStore(self.data_dir), UsageAuditStore(self.data_dir),
            snapshot_provider=self.snapshot,
        )

    def snapshot(self, _config):
        return [
            GpuSnapshot(
                index=gpu, name="sim", memory_total_mb=1000, source="sim",
                processes=tuple(
                    GpuProcessSnapshot(pid=100 + i, uid=uid, username=name, command="python x.py",
                                       host_start_id=f"s{uid}")
                    for i, (uid, name) in enumerate(self.processes.get(gpu, []))
                ),
                process_telemetry_available=True, process_utilization_available=True,
            )
            for gpu in range(2)
        ]

    def sample(self, when, **kwargs):
        (self.data_dir).mkdir(parents=True, exist_ok=True)
        (self.data_dir / "ledger.json").write_text(
            json.dumps({"version": 1, "reservations": self.reservations}), encoding="utf-8"
        )
        self.monitor.collect(when, **kwargs)
        return {(e["kind"], e["gpu"], e["username"]): e for e in self.monitor.occupancy["episodes"]}


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.h = Harness(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_booking_expires_while_process_runs(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-60), at(5))]
        h.processes = {0: [(2001, "gbkt1")]}
        self.assertEqual(h.sample(at(4)), {})
        episodes = h.sample(at(5))
        self.assertEqual(set(episodes), {("unbooked", 0, "gbkt1")})
        self.assertEqual(episodes[("unbooked", 0, "gbkt1")]["since"], to_iso(at(5)))
        again = h.sample(at(6))
        self.assertEqual(again[("unbooked", 0, "gbkt1")]["episode_id"], episodes[("unbooked", 0, "gbkt1")]["episode_id"])
        self.assertEqual(again[("unbooked", 0, "gbkt1")]["since"], to_iso(at(5)))

    def test_booking_expires_after_process_stopped(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-60), at(5))]
        h.processes = {0: [(2001, "gbkt1")]}
        h.sample(at(0))
        h.processes = {}
        self.assertIn(("idle", 0, "gbkt1"), h.sample(at(1)))
        h.sample(at(3))
        h.sample(at(4))
        self.assertEqual(h.sample(at(5)), {})
        ended = h.monitor.occupancy["ended"]
        self.assertEqual([(e["kind"], e["end_reason"]) for e in ended], [("idle", "expired")])

    def test_process_without_booking_starts_at_first_sample(self):
        h = self.h
        h.sample(at(0))
        h.processes = {1: [(2002, "gbkt2")]}
        episodes = h.sample(at(1))
        self.assertEqual(episodes[("unbooked", 1, "gbkt2")]["since"], to_iso(at(1)))
        h.processes = {}
        self.assertEqual(h.sample(at(2)), {})
        self.assertEqual(h.monitor.occupancy["ended"][0]["end_reason"], "stopped")

    def test_booked_without_process_is_idle_since_booking_start(self):
        h = self.h
        h.sample(at(0))
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(1), at(60))]
        episodes = h.sample(at(2))
        idle = episodes[("idle", 0, "gbkt1")]
        self.assertEqual(idle["since"], to_iso(at(1)))
        self.assertEqual(idle["reservation_id"], "r1")
        self.assertEqual(idle["episode_id"], h.sample(at(3))[("idle", 0, "gbkt1")]["episode_id"])

    def test_process_stops_mid_booking_idle_since_last_seen(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-10), at(60))]
        h.processes = {0: [(2001, "gbkt1")]}
        self.assertEqual(h.sample(at(0)), {})
        h.processes = {}
        idle = h.sample(at(1))[("idle", 0, "gbkt1")]
        self.assertEqual(idle["since"], to_iso(at(0)))
        h.processes = {0: [(2001, "gbkt1")]}
        self.assertEqual(h.sample(at(2)), {})
        self.assertEqual(h.monitor.occupancy["ended"][-1]["end_reason"], "used_again")
        h.processes = {}
        second = h.sample(at(3))[("idle", 0, "gbkt1")]
        self.assertEqual(second["since"], to_iso(at(2)))
        self.assertNotEqual(second["episode_id"], idle["episode_id"])

    def test_cancelled_booking_ends_idle_as_released(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-10), at(60))]
        h.sample(at(0))
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-10), at(60), status="cancelled",
                                  cancel_operation={"at": to_iso(at(1)), "op_id": "c1", "signature": "s", "actor_uid": 2001})]
        self.assertEqual(h.sample(at(1, 5)), {})
        self.assertEqual(h.monitor.occupancy["ended"][-1]["end_reason"], "released")

    def test_shared_gpu_two_users_and_an_unbooked_third(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-10), at(60)),
                          booking("r2", "alice", 2003, 0, at(-10), at(60))]
        h.processes = {0: [(2001, "gbkt1"), (2002, "gbkt2")]}
        self.assertEqual(set(h.sample(at(0))), {("idle", 0, "alice"), ("unbooked", 0, "gbkt2")})

    def test_new_booking_with_extra_sample_clears_unbooked(self):
        h = self.h
        h.processes = {0: [(2001, "gbkt1")]}
        self.assertIn(("unbooked", 0, "gbkt1"), h.sample(at(0)))
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(0, 20), at(60))]
        self.assertEqual(h.sample(at(0, 30), statistical=False), {})
        self.assertEqual(h.monitor.occupancy["ended"][-1]["end_reason"], "booked")

    def test_extra_sample_is_not_added_to_rollups(self):
        h = self.h
        h.sample(at(0))
        h.sample(at(0, 30), statistical=False)
        counts = {a["sample_count"] for a in h.monitor._rollups.values()}
        self.assertEqual(counts, {1})

    def test_restart_within_a_few_intervals_continues_episodes(self):
        h = self.h
        h.processes = {0: [(2001, "gbkt1")]}
        first = h.sample(at(0))[("unbooked", 0, "gbkt1")]
        h.build()  # monitor restart: state is reloaded from disk
        again = h.sample(at(2))[("unbooked", 0, "gbkt1")]
        self.assertEqual(again["episode_id"], first["episode_id"])
        self.assertEqual(again["since"], first["since"])

    def test_restart_after_a_long_gap_starts_fresh(self):
        h = self.h
        h.processes = {0: [(2001, "gbkt1")]}
        first = h.sample(at(0))[("unbooked", 0, "gbkt1")]
        h.build()
        later = h.sample(at(30))[("unbooked", 0, "gbkt1")]
        self.assertNotEqual(later["episode_id"], first["episode_id"])
        self.assertEqual(later["since"], to_iso(at(30)))
        self.assertEqual(h.monitor.occupancy["ended"][-1]["end_reason"], "monitor-gap")

    def test_unknown_process_does_not_make_a_holder_idle(self):
        h = self.h
        h.reservations = [booking("r1", "gbkt1", 2001, 0, at(-10), at(60))]
        h.processes = {0: [(None, "?")]}
        self.assertEqual(h.sample(at(0)), {})


class WaitForSampleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "ledger.json"
        self.path.write_text("{}", encoding="utf-8")
        self.monitor = mock.Mock(next_boundary=None)

    def tearDown(self):
        self.tmp.cleanup()

    def wait(self, stamp, scheduled_in, last_sample_ago=10.0):
        now = time.monotonic()
        return _wait_for_sample(
            threading.Event(), now + scheduled_in, now - last_sample_ago, stamp, self.path, self.monitor
        )

    def test_unchanged_ledger_waits_for_the_scheduled_sample(self):
        self.assertTrue(self.wait(_ledger_stamp(self.path), 0.3))

    def test_ledger_change_triggers_an_extra_sample(self):
        stamp = _ledger_stamp(self.path)
        self.path.write_text('{"changed": 1}', encoding="utf-8")
        self.assertFalse(self.wait(stamp, 30.0))

    def test_extra_samples_are_rate_limited(self):
        stamp = _ledger_stamp(self.path)
        self.path.write_text('{"changed": 1}', encoding="utf-8")
        self.assertTrue(self.wait(stamp, 0.3, last_sample_ago=0.0))

    def test_reservation_boundary_triggers_an_extra_sample(self):
        self.monitor.next_boundary = datetime.now(timezone.utc) - timedelta(seconds=1)
        self.assertFalse(self.wait(_ledger_stamp(self.path), 30.0))


class UsageNowTests(unittest.TestCase):
    def test_payload_reports_episodes_and_freshness(self):
        with tempfile.TemporaryDirectory() as tmp:
            h = Harness(tmp)
            h.processes = {0: [(2001, "gbkt1")]}
            h.sample(datetime.now(timezone.utc))
            payload = UsageQueryService(h.config, UsageAuditStore(h.data_dir)).now()
            self.assertEqual(payload["kind"], "usage-now")
            self.assertTrue(payload["fresh"])
            self.assertEqual([(e["kind"], e["username"]) for e in payload["episodes"]], [("unbooked", "gbkt1")])

    def test_missing_document_is_not_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp), gpu_count=2)
            payload = UsageQueryService(config, UsageAuditStore(Path(tmp))).now()
            self.assertFalse(payload["fresh"])
            self.assertEqual(payload["episodes"], [])


if __name__ == "__main__":
    unittest.main()
