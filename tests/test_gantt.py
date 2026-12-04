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
    UNBOOKED_BLOCK_SECONDS,
    UnbookedUse,
    bar_text,
    current_unbooked,
    load_display_names,
    render_gantt,
    row_labels,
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


def sample(gpu, minute, user="liu03486", status="unreserved"):
    def stamp(offset):
        return (T0 + timedelta(minutes=offset)).isoformat().replace("+00:00", "Z")

    return {
        "gpu": gpu,
        "username": user,
        "status": status,
        "window_start": stamp(minute),
        "window_end": stamp(minute + 1),
    }


class CurrentUnbookedTests(unittest.TestCase):
    def build(self, samples, sampled_minute=30):
        return current_unbooked(samples, T0 + timedelta(minutes=sampled_minute, seconds=40))

    def test_only_latest_window_counts(self):
        samples = [sample(4, 0), sample(4, 28), sample(5, 29), sample(6, 29, user="x")]
        # Windows ending at minute 30 are the newest; here that is minute 29's window.
        self.assertEqual(
            self.build(samples), [UnbookedUse(5, "liu03486"), UnbookedUse(6, "x")]
        )

    def test_process_covered_by_a_booking_later_is_not_current(self):
        samples = [sample(0, 5), sample(0, 29, status="ok")]
        self.assertEqual(self.build(samples), [])

    def test_booked_and_unbooked_in_one_window_is_booked(self):
        samples = [sample(0, 29), sample(0, 29, status="ok")]
        self.assertEqual(self.build(samples), [])

    def test_wrong_gpu_counts_and_users_stay_separate(self):
        samples = [
            sample(4, 29, status="wrong-gpu"),
            sample(4, 29, user="x"),
            sample(4, 29, user="y", status="ok"),
        ]
        self.assertEqual(
            self.build(samples), [UnbookedUse(4, "liu03486"), UnbookedUse(4, "x")]
        )

    def test_stale_samples_and_empty_are_not_current(self):
        self.assertEqual(self.build([sample(4, 10)]), [])
        self.assertEqual(self.build([]), [])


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

    def render(self, reservations, unbooked, now, names=None):
        with mock.patch.object(gantt, "_place_labels") as place:
            render_gantt(
                self.dir / "chart.png", reservations, [0, 1, 2], {}, now - timedelta(hours=2),
                48 * 3600, now, names=names, unbooked=unbooked,
            )
        figure, axes, labels = place.call_args[0]
        return axes, labels

    def test_unbooked_block_is_fixed_length_full_height_and_centred(self):
        import matplotlib.dates as mdates

        now = datetime.now(timezone.utc)
        axes, labels = self.render(
            [reservation()], [UnbookedUse(1, "liu03486")], now, {"liu03486": "Pengju"}
        )
        self.assertEqual([item[3] for item in labels], ["gong0098", "Pengju"])
        left, width, centre, _ = labels[1]
        self.assertAlmostEqual(left, mdates.date2num(now), places=4)
        self.assertAlmostEqual(width * 86400, UNBOOKED_BLOCK_SECONDS, delta=1)
        self.assertEqual(centre, 1)
        patch = [p for p in axes.patches if p.get_linestyle() == "--"][0]
        self.assertAlmostEqual(patch.get_height(), gantt.ROW_HEIGHT)
        self.assertEqual([t.get_text() for t in axes.get_legend().get_texts()],
                         ["exclusive", "shared", "no booking"])

    def test_row_with_overlapping_booking_is_split(self):
        now = datetime.now(timezone.utc)
        axes, labels = self.render(
            [reservation()], [UnbookedUse(0, "liu03486"), UnbookedUse(1, "x")], now
        )
        by_text = {item[3]: item for item in labels}
        self.assertEqual(by_text["gong0098"][2], -gantt.SPLIT_OFFSET)
        self.assertEqual(by_text["liu03486"][2], gantt.SPLIT_OFFSET)
        self.assertEqual(by_text["x"][2], 1)
        heights = sorted({round(p.get_height(), 3) for p in axes.patches})
        self.assertIn(round(gantt.SPLIT_HEIGHT, 3), heights)

    def test_booking_that_does_not_reach_now_keeps_full_row(self):
        now = datetime.now(timezone.utc)
        past = reservation()
        past["start_at"] = (now - timedelta(hours=3)).isoformat()
        past["end_at"] = (now - timedelta(hours=1)).isoformat()
        _, labels = self.render([past], [UnbookedUse(0, "liu03486")], now)
        self.assertEqual([item[2] for item in labels], [0, 0])

    def test_no_unbooked_has_no_legend_entry(self):
        now = datetime.now(timezone.utc)
        axes, _ = self.render([reservation()], [], now)
        self.assertEqual([t.get_text() for t in axes.get_legend().get_texts()],
                         ["exclusive", "shared"])

    def test_cli_unreadable_usage_warns_and_still_renders(self):
        from bk.cli import main as cli_main

        out = self.dir / "c.png"
        env = {"BK_DATA_DIR": str(self.dir / "data"), "BK_GPU_COUNT": "1",
               "BK_GPU_SIM_FILE": str(self.dir / "missing-gpu-simulation.json")}
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(
            gantt, "load_current_unbooked", side_effect=PermissionError("denied")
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
