"""Quiet flag and default_mode plumbing: ledger, broker, CLI, service, presets."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bk.broker import (
    _booking_request_payload,
    _decode_booking_request,
    _decode_edit_request,
    _edit_request_payload,
)
from bk.config import Config
from bk.ledger_schema import validate_ledger_document
from bk.models import Actor, BookingError, BookingRequest, EditRequest
from bk.presets import validate_profile
from bk.scheduler import add_booking, edit_booking
from bk.service import build_agent_context, recommend_booking, resolve_booking_mode
from bk.storage import LedgerStore
from tests.gpu_isolation import isolate_from_live_gpus

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
ACTOR = Actor(os.getuid(), "owner")


class QuietBookingTests(unittest.TestCase):
    def setUp(self):
        isolate_from_live_gpus(self)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = Config(Path(self.tmp.name) / "data", gpu_count=2)
        self.store = LedgerStore(self.config.data_dir)
        patcher = mock.patch("bk.scheduler.utc_now", return_value=NOW)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _book(self, **kwargs):
        defaults = dict(
            actor=ACTOR,
            count=1,
            duration_seconds=3600,
            start_at=NOW + timedelta(hours=2),
            mode="exclusive",
        )
        defaults.update(kwargs)
        return add_booking(self.store, self.config, BookingRequest(**defaults))

    def test_quiet_is_stored_only_when_requested(self):
        plain = self._book(preferred_gpus=[0])
        quiet = self._book(preferred_gpus=[1], quiet=True)
        self.assertNotIn("quiet", plain.reservation)
        self.assertIs(quiet.reservation["quiet"], True)
        validate_ledger_document(self.store.load())

    def test_quiet_request_is_not_swallowed_as_a_plain_duplicate(self):
        first = self._book(preferred_gpus=[0])
        self.assertTrue(first.created)
        repeated = self._book(preferred_gpus=[0])
        self.assertEqual(repeated.message, "duplicate request ignored")
        with self.assertRaisesRegex(BookingError, "conflict"):
            self._book(preferred_gpus=[0], quiet=True)

    def test_edit_toggles_quiet_before_start(self):
        created = self._book(preferred_gpus=[0])
        reservation_id = created.reservation["id"]
        edited = edit_booking(
            self.store,
            self.config,
            EditRequest(ACTOR, reservation_id, quiet=True, op_id="q-on"),
        )
        self.assertIs(edited.reservation["quiet"], True)
        edited = edit_booking(
            self.store,
            self.config,
            EditRequest(ACTOR, reservation_id, quiet=False, op_id="q-off"),
        )
        self.assertNotIn("quiet", edited.reservation)

    def test_started_reservation_rejects_quiet_change(self):
        created = self._book(
            preferred_gpus=[0], start_at=NOW, duration_seconds=7200, quiet=True
        )
        with self.assertRaisesRegex(BookingError, "quiet are immutable"):
            edit_booking(
                self.store,
                self.config,
                EditRequest(
                    ACTOR,
                    created.reservation["id"],
                    duration_seconds=10800,
                    quiet=False,
                ),
            )

    def test_broker_payload_round_trips_quiet(self):
        request = BookingRequest(ACTOR, 1, 3600, NOW, mode="exclusive", quiet=True)
        payload = _booking_request_payload(request)
        self.assertIs(payload["quiet"], True)
        self.assertIs(_decode_booking_request(payload, ACTOR).quiet, True)
        plain = _booking_request_payload(BookingRequest(ACTOR, 1, 3600, NOW))
        self.assertNotIn("quiet", plain)
        self.assertIs(_decode_booking_request(plain, ACTOR).quiet, False)
        edit = EditRequest(ACTOR, "id", quiet=False)
        decoded = _decode_edit_request(_edit_request_payload(edit), ACTOR)
        self.assertIs(decoded.quiet, False)
        untouched = _decode_edit_request(
            _edit_request_payload(EditRequest(ACTOR, "id")), ACTOR
        )
        self.assertIsNone(untouched.quiet)

    def test_ledger_rejects_non_boolean_quiet(self):
        created = self._book(preferred_gpus=[0])
        ledger = self.store.load()
        ledger["reservations"][0]["quiet"] = "yes"
        with self.assertRaisesRegex(ValueError, "quiet must be a boolean"):
            validate_ledger_document(ledger)
        self.assertTrue(created.created)

    def test_preset_profile_keeps_quiet_only_when_set(self):
        base = {"mode": "exclusive", "count": 1, "duration_seconds": 3600}
        self.assertNotIn("quiet", validate_profile(base))
        self.assertIs(validate_profile({**base, "quiet": True})["quiet"], True)
        with self.assertRaises(ValueError):
            validate_profile({**base, "quiet": "yes"})

    def test_default_mode_resolution(self):
        shared = Config(Path(self.tmp.name) / "a")
        exclusive = Config(Path(self.tmp.name) / "b", default_mode="exclusive")
        self.assertEqual(resolve_booking_mode(shared, None), "shared")
        self.assertEqual(resolve_booking_mode(exclusive, None), "exclusive")
        self.assertEqual(resolve_booking_mode(exclusive, None, share_units=1), "shared")
        self.assertEqual(resolve_booking_mode(exclusive, "shared"), "shared")
        self.assertEqual(resolve_booking_mode(shared, "exclusive"), "exclusive")

    def test_agent_surfaces_effective_mode_and_quiet(self):
        config = Config(
            Path(self.tmp.name) / "data", gpu_count=2, default_mode="exclusive"
        )
        recommendation = recommend_booking(
            config,
            self.store,
            ACTOR,
            count=1,
            duration_seconds=3600,
            start_at=NOW + timedelta(hours=1),
            quiet=True,
        )
        self.assertEqual(recommendation["request"]["mode"], "exclusive")
        self.assertIs(recommendation["request"]["quiet"], True)
        shared = recommend_booking(
            config,
            self.store,
            ACTOR,
            count=1,
            duration_seconds=3600,
            start_at=NOW + timedelta(hours=1),
            share_units=1,
        )
        self.assertEqual(shared["request"]["mode"], "shared")
        self._book(preferred_gpus=[1], start_at=NOW, quiet=True)
        context = build_agent_context(config, self.store, ACTOR, at=NOW)
        self.assertEqual(context["policy"]["default_mode"], "exclusive")
        self.assertEqual(
            context["policy"]["monitoring"]["quiet_sample_interval_seconds"], 1800
        )
        self.assertIs(context["reservations"][0]["quiet"], True)


class QuietCliTests(unittest.TestCase):
    def run_bk(self, args, data_dir, document=None):
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "src"),
            BK_DATA_DIR=str(data_dir),
            BK_GPU_COUNT="2",
            BK_BOOKING_HORIZON_DAYS="3650",
            BK_GPU_SIM_FILE=str(Path(data_dir) / "missing-gpu-simulation.json"),
        )
        if document is not None:
            path = Path(data_dir) / "config.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            path.chmod(0o600)
        return subprocess.run(
            [sys.executable, "-m", "bk", *args],
            text=True,
            capture_output=True,
            env=env,
            cwd=str(ROOT),
            check=False,
        )

    def test_exclusive_default_books_exclusive_and_share_opts_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            document = {"default_mode": "exclusive"}
            plain = self.run_bk(["1", "30m", "-g", "0", "--brief"], data, document)
            shared = self.run_bk(["1", "30m", "-g", "1", "--share", "1", "--brief"], data)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertIn("mode=exclusive", plain.stdout)
            self.assertEqual(shared.returncode, 0, shared.stderr)
            self.assertIn("mode=shared", shared.stdout)

    def test_shared_default_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_bk(["1", "30m", "--brief"], Path(tmp))
            self.assertIn("mode=shared", result.stdout)

    def test_quiet_flag_books_quiet_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            created = self.run_bk(["x", "1", "30m", "--quiet", "--brief", "--json"], data)
            self.assertEqual(created.returncode, 0, created.stderr)
            payload = json.loads(created.stdout)
            self.assertIs(payload["reservation"]["quiet"], True)
            text = self.run_bk(["x", "1", "30m", "-g", "1", "--quiet", "--brief"], data)
            self.assertIn("quiet", text.stdout)


if __name__ == "__main__":
    unittest.main()
