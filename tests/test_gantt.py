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


T0 = datetime(2026, 12, 4, 3, 0, tzinfo=timezone.utc)


def sample(gpu, minute, user="liu03486", status="unreserved", length=1):
    def stamp(offset):
        return (T0 + timedelta(minutes=offset)).isoformat().replace("+00:00", "Z")

    return {
        "gpu": gpu,
        "username": user,
        "status": status,
        "window_start": stamp(minute),
        "window_end": stamp(minute + length),
    }


def run(gpu, first, last, **kwargs):
    return [sample(gpu, minute, **kwargs) for minute in range(first, last)]


def minutes(use):
    return (use.start - T0).total_seconds() / 60, (use.end - T0).total_seconds() / 60


class UnbookedIntervalTests(unittest.TestCase):
    def build(self, samples, start=0, now=60, gap=60, minimum=600):
        return unbooked_intervals(
            samples, T0 + timedelta(minutes=start), T0 + timedelta(minutes=now), gap, minimum
        )

    def test_consecutive_minutes_become_one_span(self):
        result = self.build(run(4, 5, 25))
        self.assertEqual([(u.gpu, u.username, minutes(u)) for u in result], [(4, "liu03486", (5, 25))])

    def test_ends_where_a_booking_starts_covering_the_process(self):
        samples = run(0, 0, 30) + run(0, 30, 60, status="ok")
        result = self.build(samples)
        self.assertEqual([minutes(u) for u in result], [(0, 30)])

    def test_minute_with_booked_and_unbooked_records_is_booked(self):
        samples = run(0, 0, 20) + [sample(0, 20), sample(0, 20, status="ok")]
        self.assertEqual([minutes(u) for u in self.build(samples)], [(0, 20)])

    def test_wrong_gpu_counts_and_clip_to_window_and_now(self):
        samples = run(4, 0, 30, status="wrong-gpu")
        result = self.build(samples, start=10, now=25)
        self.assertEqual([minutes(u) for u in result], [(10, 25)])

    def test_gap_merge_and_short_spans_dropped(self):
        samples = run(4, 0, 12) + run(4, 13, 25) + run(4, 40, 45)
        # Spans 0-12 and 13-25 are a minute apart and merge; 40-45 is under 10 minutes.
        self.assertEqual([minutes(u) for u in self.build(samples, gap=60)], [(0, 25)])
        self.assertEqual(
            [minutes(u) for u in self.build(samples, gap=0)], [(0, 12), (13, 25)]
        )

    def test_ten_minute_rollup_windows_are_spans(self):
        samples = [sample(4, 0, length=10), sample(4, 10, length=10)]
        self.assertEqual([minutes(u) for u in self.build(samples)], [(0, 20)])

    def test_users_and_gpus_stay_separate(self):
        samples = run(4, 0, 15) + run(4, 0, 15, user="x") + run(5, 0, 15)
        self.assertEqual(
            sorted((u.gpu, u.username) for u in self.build(samples)),
            [(4, "liu03486"), (4, "x"), (5, "liu03486")],
        )

    def test_booked_only_is_excluded(self):
        self.assertEqual(self.build(run(4, 0, 30, status="ok")), [])

    def test_nothing_in_future(self):
        self.assertEqual(self.build(run(4, 50, 90), now=60, minimum=0)[0].end, T0 + timedelta(minutes=60))
        self.assertEqual(self.build(run(4, 70, 90), now=60, minimum=0), [])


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
        self.assertEqual([item[3] for item in labels], ["gong0098", "Pengju"])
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
