"""Quiet reservations: skipped GPUs, sparse checks and no-show reclaim on sparse evidence."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bk.config import Config
from bk.gpu import GpuProcessSnapshot, GpuSnapshot, snapshot
from bk.models import Actor, BookingRequest
from bk.monitor import UsageMonitor
from bk.quiet import QuietSampleSchedule
from bk.scheduler import add_booking
from bk.storage import LedgerStore
from bk.usage_store import UsageAuditStore

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
ACTOR = Actor(os.getuid(), "owner")
GRACE = 3600


def device(gpu, **overrides):
    return GpuSnapshot(
        index=gpu,
        name="fixture",
        source="simulation",
        process_telemetry_available=True,
        process_utilization_available=True,
        memory_total_mb=96000,
        device_uuid=f"GPU-00000000-0000-0000-0000-00000000000{gpu}",
        **overrides,
    )


class FakeGpus:
    """Snapshot provider that records every call and honours ``skip``."""

    def __init__(self, count=3):
        self.devices = {gpu: device(gpu) for gpu in range(count)}
        self.calls = []
        self.unavailable = set()

    def __call__(self, config, skip=frozenset()):
        self.calls.append(frozenset(skip))
        result = []
        for gpu, item in sorted(self.devices.items()):
            if gpu in skip:
                continue
            if gpu in self.unavailable:
                item = replace(item, process_telemetry_available=False)
            result.append(item)
        return result


class QuietSamplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Config(
            Path(self.tmp.name) / "data",
            gpu_count=3,
            no_show_grace_seconds=GRACE,
        )
        self.store = LedgerStore(self.config.data_dir)
        self.usage = UsageAuditStore(self.config.data_dir)
        self.gpus = FakeGpus()
        self.monitor = UsageMonitor(
            self.config, self.store, self.usage, snapshot_provider=self.gpus
        )
        patcher = mock.patch("bk.scheduler.utc_now", return_value=START)
        patcher.start()
        self.addCleanup(patcher.stop)

    def book(self, gpu, *, quiet, duration=7200, mode="exclusive"):
        return add_booking(
            self.store,
            self.config,
            BookingRequest(
                ACTOR,
                1,
                duration,
                START,
                mode=mode,
                preferred_gpus=[gpu],
                quiet=quiet,
            ),
        ).reservation

    def run_rounds(self, seconds, step=60, first=0):
        """Collect every ``step`` seconds; return reservations' status by round."""
        for offset in range(first, seconds + 1, step):
            self.monitor.collect(START + timedelta(seconds=offset))

    def status(self, reservation):
        return next(
            item
            for item in self.store.load()["reservations"]
            if item["id"] == reservation["id"]
        )["status"]

    def calls_at(self, gpu):
        """Offsets (in rounds) at which ``gpu`` was queried."""
        return [index for index, skip in enumerate(self.gpus.calls) if gpu not in skip]

    # --- which GPUs are sampled -------------------------------------------------

    def test_quiet_pauses_only_its_own_gpus(self):
        self.book(1, quiet=True)
        self.run_rounds(120)
        self.assertEqual(self.gpus.calls[0], frozenset())  # start sample, all GPUs
        self.assertEqual(self.gpus.calls[1], frozenset({1}))
        self.assertEqual(self.gpus.calls[2], frozenset({1}))
        self.assertEqual(self.calls_at(0), [0, 1, 2])
        self.assertEqual(self.calls_at(1), [0])

    def test_exclusive_without_quiet_does_not_pause_any_gpu(self):
        self.book(1, quiet=False)
        self.run_rounds(300)
        self.assertEqual(set(self.gpus.calls), {frozenset()})

    def test_quiet_gpu_is_reported_quiet_and_never_idle(self):
        self.book(1, quiet=True)
        self.run_rounds(120)
        collector = self.usage.load_collector_status(
            now=START + timedelta(seconds=120), expected_gpu_count=3
        )
        by_gpu = {item["gpu"]: item for item in collector["devices"]}
        self.assertTrue(by_gpu[1]["quiet"])
        self.assertTrue(by_gpu[1]["identity_only"])
        self.assertFalse(by_gpu[1]["device_telemetry"])
        self.assertEqual(by_gpu[1]["last_sampled_at"], "2030-01-01T12:00:00Z")
        self.assertNotIn("quiet", by_gpu[0])
        # A deliberate quiet window is not a degraded collector.
        self.assertEqual(collector["state"], "running")

    def test_sparse_schedule_start_interval_and_final_minute(self):
        schedule = QuietSampleSchedule(1800, 60)
        reservation = {
            "id": "r1",
            "status": "active",
            "quiet": True,
            "gpus": [4],
            "start_at": "2030-01-01T12:00:00Z",
            "end_at": "2030-01-01T13:00:00Z",
        }
        sampled = []
        for offset in range(0, 3600, 60):
            now = START + timedelta(seconds=offset)
            plan = schedule.plan([reservation], now)
            if reservation["id"] in plan.due:
                sampled.append((offset, plan.due["r1"]))
                self.assertEqual(plan.protected, frozenset())
            else:
                self.assertEqual(plan.protected, frozenset({4}))
            schedule.commit(plan, [reservation], now)
        self.assertEqual(sampled, [(0, "start"), (1800, "interval"), (3540, "final")])

    def test_interval_sample_inside_final_minute_counts_as_final(self):
        schedule = QuietSampleSchedule(1800, 60)
        reservation = {
            "id": "r1",
            "status": "active",
            "quiet": True,
            "gpus": [0],
            "start_at": "2030-01-01T12:00:00Z",
            "end_at": "2030-01-01T13:00:00Z",
        }
        samples = 0
        for offset in (0, 1800, 3600 - 30, 3600 - 20):
            now = START + timedelta(seconds=offset)
            plan = schedule.plan([reservation], now)
            samples += reservation["id"] in plan.due
            schedule.commit(plan, [reservation], now)
        self.assertEqual(samples, 3)

    def test_restart_samples_quiet_gpu_once_like_a_start(self):
        self.book(1, quiet=True)
        self.run_rounds(120)
        restarted = FakeGpus()
        monitor = UsageMonitor(
            self.config, self.store, self.usage, snapshot_provider=restarted
        )
        monitor.collect(START + timedelta(seconds=180))
        monitor.collect(START + timedelta(seconds=240))
        self.assertEqual(restarted.calls, [frozenset(), frozenset({1})])

    def test_nvidia_smi_fallback_skips_the_whole_query_in_a_quiet_round(self):
        config = Config(Path(self.tmp.name) / "fallback", gpu_count=3)
        with (
            mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""}),
            mock.patch("bk.gpu._nvml_sampler", return_value=None),
            mock.patch(
                "bk.gpu._nvidia_smi_snapshot",
                side_effect=AssertionError("must not query every device"),
            ) as smi,
        ):
            devices = snapshot(config, skip={1})
            smi.assert_not_called()
        self.assertTrue(devices[1].quiet)
        self.assertFalse(devices[0].quiet)
        self.assertEqual(devices[0].source, "none")
        with (
            mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""}),
            mock.patch("bk.gpu._nvml_sampler", return_value=None),
            mock.patch(
                "bk.gpu._nvidia_smi_snapshot", return_value=[device(0), device(1)]
            ) as smi,
        ):
            self.assertEqual(len(snapshot(config)), 2)
            smi.assert_called_once()

    def test_monitor_warns_when_the_fallback_cannot_sample_other_gpus(self):
        def unknown_provider(config, skip=frozenset()):
            return [GpuSnapshot(index=gpu, name="unknown") for gpu in range(3)]

        monitor = UsageMonitor(
            self.config, self.store, self.usage, snapshot_provider=unknown_provider
        )
        self.book(1, quiet=True)
        monitor.collect(START)
        result = monitor.collect(START + timedelta(seconds=60))
        self.assertTrue(
            any("nvidia-smi fallback" in warning for warning in result.warnings),
            result.warnings,
        )

    def test_simulation_file_skips_quiet_gpu_but_keeps_identity(self):
        path = Path(self.tmp.name) / "sim.json"
        path.write_text(
            json.dumps(
                {
                    "gpus": [
                        {"index": 0, "name": "a", "memory_total_mb": 10},
                        {
                            "index": 1,
                            "name": "b",
                            "memory_total_mb": 10,
                            "memory_used_mb": 9,
                            "utilization_percent": 99,
                            "uuid": "GPU-00000000-0000-0000-0000-000000000001",
                        },
                    ]
                }
            )
        )
        with mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": str(path)}):
            devices = snapshot(Config(Path(self.tmp.name) / "x", gpu_count=2), skip={1})
        self.assertFalse(devices[0].quiet)
        self.assertTrue(devices[1].quiet)
        self.assertEqual(devices[1].memory_used_mb, 0)
        self.assertIsNone(devices[1].utilization_percent)
        self.assertTrue(devices[1].device_uuid.endswith("1"))

    # --- no-show reclaim on sparse evidence --------------------------------------

    def test_normal_no_show_is_reclaimed_after_grace_with_60_second_samples(self):
        reservation = self.book(0, quiet=False)
        self.run_rounds(GRACE - 60)
        self.assertEqual(self.status(reservation), "active")
        self.run_rounds(GRACE + 120, first=GRACE)
        self.assertEqual(self.status(reservation), "cancelled")

    def test_quiet_no_show_is_reclaimed_after_about_one_hour_on_sparse_samples(self):
        reservation = self.book(1, quiet=True)
        self.run_rounds(GRACE - 60)
        self.assertEqual(self.status(reservation), "active")
        self.run_rounds(GRACE + 180, first=GRACE)
        self.assertEqual(self.status(reservation), "cancelled")
        self.assertEqual(self.calls_at(1)[:3], [0, 30, 60])  # start, +30 min, +60 min
        evidence = self.store.load()["reservations"][0]["no_show"]
        self.assertEqual(evidence["absent_samples"], 3)

    def test_owner_process_at_any_sparse_sample_prevents_reclaim(self):
        reservation = self.book(1, quiet=True)
        self.run_rounds(1740)
        process = GpuProcessSnapshot(
            pid=77, uid=ACTOR.uid, host_start_id="boot:77:1", gpu_memory_mb=1
        )
        self.gpus.devices[1] = device(1, processes=(process,))
        self.run_rounds(1860, first=1800)
        self.gpus.devices[1] = device(1)
        self.run_rounds(3 * GRACE, first=1920)
        self.assertEqual(self.status(reservation), "active")
        evidence = self.store.load()["reservations"][0]["no_show"]
        self.assertTrue(evidence["ever_started"])

    def test_unavailable_sparse_sample_retains_the_booking(self):
        reservation = self.book(1, quiet=True, duration=4 * 3600)
        self.run_rounds(1740)
        self.gpus.unavailable.add(1)
        self.run_rounds(1860, first=1800)
        self.gpus.unavailable.clear()
        self.run_rounds(GRACE + 180, first=1920)
        # The sample at t=3600 starts a new absence window, not a full one.
        self.assertEqual(self.status(reservation), "active")
        self.run_rounds(2 * GRACE + 120, first=GRACE + 240)
        self.assertEqual(self.status(reservation), "cancelled")

    def test_missing_monitor_gap_longer_than_the_bound_restarts_the_proof(self):
        reservation = self.book(1, quiet=True)
        self.run_rounds(0)
        # The monitor was down for 50 minutes: gap 3000 s > 1800 s + 90 s.
        self.run_rounds(GRACE + 600, step=60, first=3000)
        self.assertEqual(self.status(reservation), "active")

    def test_stale_sparse_evidence_is_not_reclaimed_between_samples(self):
        reservation = self.book(1, quiet=True)
        self.run_rounds(GRACE + 60)
        self.assertEqual(self.status(reservation), "cancelled")
        # Another quiet booking: evidence is complete at the sample, retained after.
        second = self.book(2, quiet=True)
        self.monitor.collect(START + timedelta(seconds=GRACE + 120))
        self.assertEqual(self.status(second), "active")

    def test_quiet_evidence_is_untouched_between_sparse_checks(self):
        self.book(1, quiet=True)
        self.run_rounds(1500)
        evidence = self.store.load()["reservations"][0]["no_show"]
        self.assertEqual(evidence["last_observed_at"], "2030-01-01T12:00:00Z")
        self.assertEqual(evidence["absent_samples"], 1)


class QuietStatusTests(unittest.TestCase):
    def run_bk(self, args, data_dir, sim):
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "src"),
            BK_DATA_DIR=str(data_dir),
            BK_GPU_COUNT="2",
            BK_BOOKING_HORIZON_DAYS="3650",
            BK_GPU_SIM_FILE=str(sim),
        )
        return subprocess.run(
            [sys.executable, "-m", "bk", *args],
            text=True,
            capture_output=True,
            env=env,
            cwd=str(ROOT),
            check=False,
        )

    def test_status_and_agent_context_report_quiet_instead_of_idle_or_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            sim = Path(tmp) / "sim.json"
            sim.write_text(
                json.dumps(
                    {
                        "gpus": [
                            {"index": 0, "name": "a", "memory_total_mb": 1000},
                            {
                                "index": 1,
                                "name": "b",
                                "memory_total_mb": 1000,
                                "memory_used_mb": 900,
                                "utilization_percent": 100,
                            },
                        ]
                    }
                )
            )
            booked = self.run_bk(
                ["x", "1", "30m", "-g", "1", "--quiet", "--brief"], data, sim
            )
            self.assertEqual(booked.returncode, 0, booked.stderr)
            status = self.run_bk(["st"], data, sim)
            self.assertEqual(status.returncode, 0, status.stderr)
            row = next(
                line for line in status.stdout.splitlines() if line.startswith("1 ")
            )
            self.assertIn("quiet", row)
            self.assertNotIn("busy", row)
            self.assertNotIn("idle", row)
            self.assertIn("quiet window: not sampled; no sample yet", status.stdout)
            context = json.loads(
                self.run_bk(["agent", "context", "--compact"], data, sim).stdout
            )
            live = {gpu["index"]: gpu["live"] for gpu in context["gpu_advice"]["gpus"]}
            self.assertEqual(live[1]["status"], "quiet")
            self.assertIn("last_sample_at", live[1])
            self.assertNotEqual(live[0]["status"], "quiet")
            self.assertNotIn("last_sample_at", live[0])


if __name__ == "__main__":
    unittest.main()
