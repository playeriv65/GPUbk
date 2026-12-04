import contextlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bk import gantt
from bk.gantt import (
    MAX_NAMES_BYTES,
    UnbookedUse,
    bar_text,
    load_display_names,
    render_gantt,
    row_labels,
    unbooked_intervals,
)

ROOT = Path(__file__).resolve().parents[1]


def reservation(username="gong0098", label="dlora-demand-gpu13"):
    start = datetime.now(timezone.utc)
    return {
        "username": username,
        "label": label,
        "mode": "exclusive",
        "gpus": [0],
        "start_at": start.isoformat(),
        "end_at": (start + timedelta(hours=1)).isoformat(),
    }


def event(kind, gpu, minute, key, user="liu03486", status="unreserved"):
    stamp = datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc) + timedelta(minutes=minute)
    return {
        "event": kind,
        "gpu": gpu,
        "key": key,
        "username": user,
        "status": status,
        "timestamp": stamp.isoformat().replace("+00:00", "Z"),
    }


T0 = datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc)


def minutes(use):
    return (use.start - T0).total_seconds() / 60, (use.end - T0).total_seconds() / 60


class UnbookedIntervalTests(unittest.TestCase):
    def build(self, events, start=0, now=60, gap=600):
        return unbooked_intervals(
            events, T0 + timedelta(minutes=start), T0 + timedelta(minutes=now), gap
        )

    def test_start_and_stop(self):
        result = self.build([event("process-start", 4, 5, "a"), event("process-stop", 4, 20, "a")])
        self.assertEqual([(u.gpu, u.username, minutes(u)) for u in result], [(4, "liu03486", (5, 20))])

    def test_still_running_ends_now(self):
        result = self.build([event("process-start", 4, 30, "a")], now=45)
        self.assertEqual(minutes(result[0]), (30, 45))

    def test_clip_to_window_start(self):
        result = self.build(
            [event("process-start", 4, 5, "a"), event("process-stop", 4, 20, "a"),
             event("process-stop", 5, 40, "b")],
            start=10,
        )
        self.assertEqual(sorted((u.gpu, minutes(u)) for u in result), [(4, (10, 20)), (5, (10, 40))])

    def test_merge_overlap_adjacent_and_gap(self):
        events = [
            event("process-start", 4, 0, "a"), event("process-stop", 4, 10, "a"),
            event("process-start", 4, 10, "b"), event("process-stop", 4, 15, "b"),
            event("process-start", 4, 5, "c"), event("process-stop", 4, 12, "c"),
            event("process-start", 4, 20, "d"), event("process-stop", 4, 25, "d"),
            event("process-start", 4, 40, "e"), event("process-stop", 4, 50, "e"),
        ]
        spans = [minutes(u) for u in self.build(events, gap=600)]
        self.assertEqual(spans, [(0, 25), (40, 50)])

    def test_users_and_gpus_stay_separate(self):
        events = [
            event("process-start", 4, 0, "a"), event("process-start", 4, 0, "b", user="x"),
            event("process-start", 5, 0, "c"),
        ]
        self.assertEqual(
            sorted((u.gpu, u.username) for u in self.build(events)),
            [(4, "liu03486"), (4, "x"), (5, "liu03486")],
        )

    def test_booked_and_other_events_excluded(self):
        events = [
            event("process-start", 4, 0, "a", status="ok"),
            event("process-stop", 4, 10, "a", status="ok"),
            event("workload-change", 4, 0, "w"),
            event("process-start", 4, 0, "z", status="unreserved") | {"gpu": None},
        ]
        self.assertEqual(self.build(events), [])

    def test_nothing_in_future(self):
        result = self.build([event("process-start", 4, 50, "a"), event("process-stop", 4, 90, "a")], now=60)
        self.assertEqual(minutes(result[0]), (50, 60))
        self.assertEqual(self.build([event("process-start", 4, 70, "a")], now=60), [])


class GanttNamesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text):
        path = self.dir / "names.json"
        path.write_text(text, encoding="utf-8")
        return path

    def test_label_is_ignored(self):
        self.assertEqual(bar_text(reservation(), {}), "gong0098")

    def test_mapping_used_and_fallback_to_user_name(self):
        names = load_display_names(self.write('{"gong0098": " Haoyu "}'))
        self.assertEqual(bar_text(reservation(), names), "Haoyu")
        self.assertEqual(bar_text(reservation("zelin4593"), names), "zelin4593")

    def test_bad_files_rejected(self):
        for text in ("[]", "{", '{"a": 1}', '{"a": "  "}', '{"a": null}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_display_names(self.write(text))
        with self.assertRaises(ValueError):
            load_display_names(self.write('{"a": "' + "x" * MAX_NAMES_BYTES + '"}'))
        with self.assertRaises(ValueError):
            load_display_names(self.dir / "missing.json")

    def test_render_draws_names_not_labels(self):
        now = datetime.now(timezone.utc)
        path = self.dir / "chart.png"
        with mock.patch.object(gantt, "_place_labels") as place:
            render_gantt(
                path,
                [reservation()],
                [0],
                {},
                now - timedelta(hours=1),
                7200,
                now,
                names={"gong0098": "Haoyu"},
            )
        self.assertEqual([item[3] for item in place.call_args[0][2]], ["Haoyu"])
        self.assertGreater(path.stat().st_size, 0)

    def test_render_unbooked_labels_and_legend(self):
        now = datetime.now(timezone.utc)
        uses = [
            UnbookedUse(1, "liu03486", now - timedelta(hours=1), now),
            UnbookedUse(7, "ghost", now - timedelta(hours=1), now),
        ]
        path = self.dir / "chart.png"
        with mock.patch.object(gantt, "_place_labels") as place:
            render_gantt(
                path, [reservation()], [0, 1], {}, now - timedelta(hours=2), 7200, now,
                names={"liu03486": "Pengju"}, unbooked=uses,
            )
        labels = place.call_args[0][2]
        self.assertEqual([item[3] for item in labels], ["gong0098", "Pengju (no booking)"])
        self.assertEqual([item[4] for item in labels], [False, True])
        figure_legend = [t.get_text() for t in place.call_args[0][1].get_legend().get_texts()]
        self.assertEqual(figure_legend, ["exclusive", "shared", "no booking"])

    def test_render_without_unbooked_has_no_legend_entry(self):
        now = datetime.now(timezone.utc)
        with mock.patch.object(gantt, "_place_labels") as place:
            render_gantt(self.dir / "c.png", [reservation()], [0], {}, now - timedelta(hours=1), 7200, now)
        texts = [t.get_text() for t in place.call_args[0][1].get_legend().get_texts()]
        self.assertEqual(texts, ["exclusive", "shared"])

    def test_cli_unreadable_usage_warns_and_still_renders(self):
        from bk.cli import main as cli_main

        out = self.dir / "c.png"
        env = {"BK_DATA_DIR": str(self.dir / "data"), "BK_GPU_COUNT": "1",
               "BK_GPU_SIM_FILE": str(self.dir / "missing-gpu-simulation.json")}
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(
            gantt, "load_unbooked_intervals", side_effect=PermissionError("denied")
        ), contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli_main(["tl", "--png", str(out)]), 0)
        self.assertEqual(stderr.getvalue().count("warning: unbooked GPU use not drawn"), 1)
        self.assertTrue(out.exists())

    def test_mixed_server_and_max_q(self):
        labels = {0: "PRO 6000 Server", 2: "PRO 6000 Max-Q", 3: "PRO 6000 Server"}
        self.assertEqual(
            row_labels([0, 2, 3], labels), ["0 Server", "2 Max-Q", "3 Server"]
        )

    def test_identical_labels_show_index_only(self):
        labels = {0: "PRO 6000 Server", 1: "PRO 6000 Server"}
        self.assertEqual(row_labels([0, 1], labels), ["0", "1"])
        self.assertEqual(row_labels([3], {3: "PRO 6000 Server"}), ["3"])

    def test_empty_label_shows_index_only(self):
        labels = {0: "PRO 6000 Server", 1: "", 2: "PRO 6000 Max-Q"}
        self.assertEqual(
            row_labels([0, 1, 2, 3], labels), ["0 Server", "1", "2 Max-Q", "3"]
        )
        self.assertEqual(row_labels([0, 1], {}), ["0", "1"])

    def test_chart_is_wide(self):
        now = datetime.now(timezone.utc)
        for gpus in ([0], list(range(10)), list(range(16))):
            path = self.dir / f"chart{len(gpus)}.png"
            render_gantt(
                path, [reservation()], gpus, {}, now - timedelta(hours=1), 7200, now
            )
            width, height = struct.unpack(">II", path.read_bytes()[16:24])
            self.assertGreaterEqual(width / height, 2.8, (len(gpus), width, height))

    def run_bk(self, args):
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(ROOT / "src"),
            BK_DATA_DIR=str(self.dir / "data"),
            BK_GPU_COUNT="1",
            BK_GPU_SIM_FILE=str(self.dir / "missing-gpu-simulation.json"),
        )
        return subprocess.run(
            [sys.executable, "-m", "bk"] + args,
            text=True,
            capture_output=True,
            env=env,
            stdin=subprocess.DEVNULL,
        )

    def test_cli_names_requires_png(self):
        result = self.run_bk(["tl", "--names", str(self.write("{}"))])
        self.assertEqual(result.returncode, 2)
        self.assertIn("--names requires --png", result.stderr)

    def test_cli_bad_names_file_fails(self):
        result = self.run_bk(
            ["tl", "--png", str(self.dir / "c.png"), "--names", str(self.write("[]"))]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("JSON object", result.stderr)

    def test_cli_png_with_names(self):
        out = self.dir / "c.png"
        result = self.run_bk(
            ["tl", "--png", str(out), "--names", str(self.write("{}"))]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
