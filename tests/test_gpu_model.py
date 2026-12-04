import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from gpu_isolation import isolate_from_live_gpus

from bk.collector_status import (
    CollectorStatusError,
    collector_document,
    validate_collector_document,
)
from bk.config import Config
from bk.device_identity import cached_device_names
from bk.gpu import GpuSnapshot
from bk.gpu_model import apply_model_filter, short_model_labels
from bk.models import MODE_EXCLUSIVE, Actor, BookingError
from bk.monitor import _collector_devices
from bk.service import build_agent_context, recommend_booking, submit_booking
from bk.storage import LedgerStore
from bk.usage_store import UsageAuditStore

ROOT = Path(__file__).resolve().parents[1]
LARGE = "Vendor Card X Large Edition"
SMALL = "Vendor Card X Small Workstation Edition"
# Mixed host: indices 2 and 5 are the small model, the rest are the large one.
NAMES = [SMALL if index in {2, 5} else LARGE for index in range(10)]
START = datetime(2031, 6, 1, 12, 0, tzinfo=timezone.utc)


def simulation_document(names):
    return {
        "gpus": [
            {
                "index": index,
                "name": name,
                "memory_total_mb": 24000,
                "memory_used_mb": 100 * index,
                "utilization_percent": 0,
            }
            for index, name in enumerate(names)
        ]
    }


class ModelFilterTests(unittest.TestCase):
    def setUp(self):
        isolate_from_live_gpus(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.simulation = self.root / "gpus.json"
        self.simulation.write_text(json.dumps(simulation_document(NAMES)))
        environment = mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": str(self.simulation)})
        environment.start()
        self.addCleanup(environment.stop)
        clock = mock.patch("bk.scheduler.utc_now", return_value=START - timedelta(days=1))
        clock.start()
        self.addCleanup(clock.stop)
        self.config = Config(data_dir=self.root / "data", gpu_count=10, max_shared_users=2)
        self.store = LedgerStore(self.config.data_dir)
        self.actor = Actor(os.getuid() + 1, "user")

    def book(self, **kwargs):
        values = {"count": 1, "duration_seconds": 3600, "start_at": START}
        values.update(kwargs)
        return submit_booking(self.config, self.store, self.actor, **values)

    def test_substring_match_is_case_insensitive_and_selects_only_matching_devices(self):
        selection = apply_model_filter(self.config, "small WORKSTATION", count=2)
        self.assertEqual(selection.matching_gpus, [2, 5])
        self.assertEqual(selection.excluded_gpus, [0, 1, 3, 4, 6, 7, 8, 9])
        large = apply_model_filter(self.config, "large edition")
        self.assertEqual(large.matching_gpus, [0, 1, 3, 4, 6, 7, 8, 9])

    def test_mixed_model_allocation_chooses_only_matching_devices(self):
        small = self.book(count=2, mode=MODE_EXCLUSIVE, model="small")
        self.assertEqual(sorted(small.result.reservation["gpus"]), [2, 5])
        large = self.book(count=3, mode=MODE_EXCLUSIVE, model="large")
        self.assertEqual(len(large.result.reservation["gpus"]), 3)
        self.assertTrue(set(large.result.reservation["gpus"]) <= {0, 1, 3, 4, 6, 7, 8, 9})
        self.assertFalse(large.result.queued)

    def test_model_filter_combines_with_request_exclusions(self):
        submission = self.book(count=1, model="large", excluded_gpus=[0, 1, 3, 4, 6, 7, 8])
        self.assertEqual(submission.result.reservation["gpus"], [9])

    def test_count_larger_than_matching_devices_fails_fast(self):
        with self.assertRaisesRegex(BookingError, "only 2 enabled GPU"):
            self.book(count=3, model="small")
        self.assertEqual(self.store.load()["reservations"], [])

    def test_no_match_lists_the_models_present(self):
        with self.assertRaises(BookingError) as caught:
            self.book(model="nonexistent")
        message = str(caught.exception)
        self.assertIn("no enabled GPU matches model 'nonexistent'", message)
        self.assertIn(f"{LARGE!r} on GPU 0,1,3,4,6,7,8,9", message)
        self.assertIn(f"{SMALL!r} on GPU 2,5", message)

    def test_fixed_gpu_conflicting_with_model_is_an_error(self):
        with self.assertRaisesRegex(BookingError, "GPU 1 is .*Large Edition"):
            self.book(preferred_gpus=[1], model="small")
        compatible = self.book(preferred_gpus=[2], model="small")
        self.assertEqual(compatible.result.reservation["gpus"], [2])

    def test_empty_model_is_rejected(self):
        with self.assertRaisesRegex(BookingError, "must not be empty"):
            apply_model_filter(self.config, "  ")

    def test_recommendation_echoes_model_and_context_exposes_names(self):
        recommendation = recommend_booking(
            self.config,
            self.store,
            self.actor,
            count=2,
            duration_seconds=3600,
            start_at=START,
            model="small",
        )
        self.assertEqual(sorted(recommendation["recommendation"]["gpus"]), [2, 5])
        self.assertEqual(recommendation["request"]["model"], "small")
        self.assertEqual(recommendation["request"]["excluded_gpus"], [])
        context = build_agent_context(self.config, self.store, self.actor, at=START)
        self.assertEqual(
            {item["index"]: item["name"] for item in context["gpu_advice"]["gpus"]},
            dict(enumerate(NAMES)),
        )
        self.assertTrue(context["capabilities"]["request_gpu_model_filter"])

    def test_unknown_names_are_not_eligible(self):
        document = simulation_document(NAMES)
        document["gpus"][4]["name"] = "unknown"
        self.simulation.write_text(json.dumps(document))
        self.assertEqual(cached_device_names(self.config).get(4), None)
        selection = apply_model_filter(self.config, "large")
        self.assertNotIn(4, selection.matching_gpus)

    def test_short_labels_drop_words_shared_by_every_model(self):
        labels = short_model_labels(dict(enumerate(NAMES)))
        self.assertEqual(labels[0], "Large")
        self.assertEqual(labels[2], "Small Workstation")
        self.assertEqual(short_model_labels({0: LARGE, 1: LARGE}), {0: LARGE, 1: LARGE})

    def test_short_labels_keep_the_product_name(self):
        server = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        max_q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
        self.assertEqual(
            short_model_labels({0: server, 1: max_q}),
            {0: "PRO 6000 Server", 1: "PRO 6000 Max-Q"},
        )
        self.assertEqual(
            short_model_labels({0: "NVIDIA A100-SXM4-80GB", 1: "NVIDIA H100 80GB HBM3"}),
            {0: "A100-SXM4-80GB", 1: "H100 80GB HBM3"},
        )


class PausedTelemetryTests(unittest.TestCase):
    """Names come from the persisted identity, not from a live sample."""

    def setUp(self):
        isolate_from_live_gpus(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Config(
            data_dir=Path(self.tmp.name) / "data", gpu_count=4, booking_horizon_days=3650
        )
        self.store = LedgerStore(self.config.data_dir)
        self.now = datetime.now(timezone.utc).replace(microsecond=0)
        environment = mock.patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""})
        environment.start()
        self.addCleanup(environment.stop)

    def write_identity(self, names):
        devices = [
            GpuSnapshot(
                index=index,
                name=name,
                device_uuid=f"GPU-00000000-0000-0000-0000-00000000000{index}",
                source="identity-cache",
                process_telemetry_available=False,
                process_utilization_available=False,
            )
            for index, name in enumerate(names)
        ]
        UsageAuditStore(self.config.data_dir).save_collector_status(
            collector_document(
                monitor_id="model-test",
                status="degraded",
                uid=os.getuid(),
                pid=os.getpid(),
                hostname="test-host",
                heartbeat_interval_seconds=60,
                sample_interval_seconds=10,
                rollup_seconds=60,
                started_at=self.now - timedelta(minutes=10),
                sampled_at=self.now,
                devices=_collector_devices(devices, 4),
                stable_device_identifier_gap=[],
                process_telemetry_gap=[0, 1, 2, 3],
                process_utilization_gap=[],
            )
        )

    def test_filter_works_while_sampling_is_paused_and_live_names_are_unknown(self):
        self.write_identity([LARGE, SMALL, "", LARGE])
        names = cached_device_names(self.config, self.now)
        self.assertEqual(names, {0: LARGE, 1: SMALL, 3: LARGE})
        selection = apply_model_filter(self.config, "small", names=names)
        self.assertEqual(selection.matching_gpus, [1])
        # A GPU with no cached name is never eligible, even though it matches nothing else.
        self.assertEqual(
            apply_model_filter(self.config, "large", names=names).matching_gpus, [0, 3]
        )
        recommendation = recommend_booking(
            self.config,
            self.store,
            Actor(os.getuid() + 1, "user"),
            count=1,
            duration_seconds=3600,
            start_at=START,
            model="small",
        )
        self.assertEqual(recommendation["recommendation"]["gpus"], [1])

    def test_missing_identity_reports_that_no_names_are_known(self):
        with self.assertRaisesRegex(BookingError, "no GPU model names are known"):
            apply_model_filter(self.config, "large")

    def test_collector_records_names_and_rejects_invalid_ones(self):
        devices = _collector_devices(
            [GpuSnapshot(0, "Name\x01é", source="nvml"), GpuSnapshot(1, "unknown")], 3
        )
        self.assertEqual(devices[0]["device_name"], "Name??")
        self.assertNotIn("device_name", devices[1])
        self.assertNotIn("device_name", devices[2])
        payload = collector_document(
            monitor_id="x",
            status="degraded",
            uid=1,
            pid=1,
            hostname="h",
            heartbeat_interval_seconds=60,
            sample_interval_seconds=10,
            rollup_seconds=60,
            started_at=self.now,
            sampled_at=self.now,
            devices=devices,
            stable_device_identifier_gap=[0, 1, 2],
            process_telemetry_gap=[1, 2],
            process_utilization_gap=[],
        )
        payload["devices"][0]["device_name"] = "bad\x00name"
        with self.assertRaises(CollectorStatusError):
            validate_collector_document(payload)


class ModelCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.simulation = self.root / "gpus.json"
        self.simulation.write_text(json.dumps(simulation_document(NAMES)))

    def run_bk(self, *args):
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "src"),
            BK_DATA_DIR=str(self.root / "data"),
            BK_GPU_COUNT="10",
            BK_MAX_SHARED_USERS="2",
            BK_BOOKING_HORIZON_DAYS="3650",
            BK_GPU_SIM_FILE=str(self.simulation),
        )
        return subprocess.run(
            [sys.executable, "-m", "bk", *args],
            text=True,
            capture_output=True,
            env=env,
            cwd=str(ROOT),
            check=False,
        )

    def test_book_by_model_and_report_errors(self):
        booked = self.run_bk("x", "2", "30m", "--model", "small", "--json")
        self.assertEqual(booked.returncode, 0, booked.stderr)
        self.assertEqual(sorted(json.loads(booked.stdout)["reservation"]["gpus"]), [2, 5])
        missing = self.run_bk("1", "30m", "--model", "nope")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("models present", missing.stderr)
        conflict = self.run_bk("1", "30m", "--gpu", "0", "--model", "small")
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("conflicts with model", conflict.stderr)

    def test_agent_recommend_and_status_show_model_names(self):
        recommended = self.run_bk(
            "agent", "recommend", "2", "30m", "--model", "large", "--compact"
        )
        payload = json.loads(recommended.stdout)
        self.assertEqual(payload["request"]["model"], "large")
        self.assertTrue(set(payload["recommendation"]["gpus"]) <= {0, 1, 3, 4, 6, 7, 8, 9})
        status = self.run_bk("st")
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("Small Workstation", status.stdout)


if __name__ == "__main__":
    unittest.main()
