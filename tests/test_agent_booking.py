import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bk import agent_booking
from bk.agent_booking import (
    AGENT_BOOKING_AUTO,
    AGENT_BOOKING_MANUAL,
    AGENT_BOOKING_RULES,
    AGENT_BOOKING_SWITCH,
    agent_booking_document,
    load_agent_booking_mode,
    save_agent_booking_mode,
)
from bk.cli import main as cli_main
from bk.skill import skill_text


class AgentBookingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "gpubk" / "agent.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_is_manual_and_round_trip_is_private(self):
        self.assertEqual(load_agent_booking_mode(self.path), AGENT_BOOKING_MANUAL)
        save_agent_booking_mode(AGENT_BOOKING_AUTO, self.path)
        self.assertEqual(load_agent_booking_mode(self.path), AGENT_BOOKING_AUTO)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode), 0o700)
        save_agent_booking_mode(AGENT_BOOKING_MANUAL, self.path)
        self.assertEqual(load_agent_booking_mode(self.path), AGENT_BOOKING_MANUAL)

    def test_invalid_mode_and_file_fail_fast(self):
        with self.assertRaises(ValueError):
            save_agent_booking_mode("yolo", self.path)
        self.path.parent.mkdir(parents=True)
        self.path.write_text('{"schema_version": "gpubk.agent-settings.v1", "booking_mode": "x"}')
        with self.assertRaises(ValueError):
            load_agent_booking_mode(self.path)

    def test_document_has_rule_and_opposite_change_command(self):
        manual = agent_booking_document(self.path)
        self.assertEqual(
            manual,
            {
                "mode": "manual",
                "rule": AGENT_BOOKING_RULES["manual"],
                "change": AGENT_BOOKING_SWITCH["auto"],
                "switch_command": "bk agent booking auto",
            },
        )
        save_agent_booking_mode("auto", self.path)
        auto = agent_booking_document(self.path)
        self.assertEqual(auto["mode"], "auto")
        self.assertEqual(auto["rule"], AGENT_BOOKING_RULES["auto"])
        self.assertEqual(auto["change"], AGENT_BOOKING_SWITCH["manual"])
        self.assertEqual(auto["switch_command"], "bk agent booking manual")
        self.assertIn("agents then book and release only when the user asks", auto["change"])
        self.assertIn("release when the work is done", manual["change"])

    def test_rules_cover_release_in_both_modes(self):
        manual = AGENT_BOOKING_RULES["manual"]
        self.assertIn("cancel a reservation only when the user asks", manual)
        self.assertIn("do not release it", manual)
        self.assertIn("until HH:MM", manual)
        auto = AGENT_BOOKING_RULES["auto"]
        self.assertIn("release (cancel or shorten)", auto)
        self.assertIn("tell the user what you booked or released", auto)

    def test_each_uid_uses_its_own_config_directory(self):
        other = Path(self.tmp.name) / "other" / "gpubk" / "agent.json"
        save_agent_booking_mode("auto", self.path)
        self.assertEqual(load_agent_booking_mode(other), AGENT_BOOKING_MANUAL)
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": self.tmp.name}):
            self.assertEqual(agent_booking.agent_settings_path(), self.path)
            self.assertEqual(load_agent_booking_mode(), AGENT_BOOKING_AUTO)

    def test_cli_prints_and_sets_mode(self):
        import contextlib
        import io
        import json

        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": self.tmp.name}):
            for argv, expected in (
                (["agent", "booking", "--json"], "manual"),
                (["agent", "booking", "auto", "--json"], "auto"),
                (["agent", "booking", "--json"], "auto"),
            ):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(cli_main(argv), 0)
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["mode"], expected)
                self.assertIn("agents then", payload["change"])
                self.assertTrue(payload["switch_command"].startswith("bk agent booking "))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli_main(["agent", "booking", "manual"]), 0)
            self.assertIn("set to: manual", out.getvalue())
            self.assertIn("bk agent booking auto", out.getvalue())

    def test_skill_documents_the_mode(self):
        text = skill_text()
        self.assertIn("agent_booking", text)
        self.assertIn("bk agent booking auto", text)
        self.assertIn("mention once that you can book it with GPUBK", text)
        self.assertNotIn("10 minutes", text)


if __name__ == "__main__":
    unittest.main()
