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
    draw_gantt,
    load_current_unbooked,
    load_display_names,
    merged_bars,
    render_gantt,
    row_labels,
    unbooked_from_episodes,
)

ROOT = Path(__file__).resolve().parents[1]


def reservation(username="bob01", label="project-x"):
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


def episode(kind, gpu, user):
    return {"kind": kind, "gpu": gpu, "username": user, "episode_id": "e", "since": "2026-12-04T03:00:00Z"}


class MergedBarsTests(unittest.TestCase):
    def booking(self, user, start_h, end_h, gpus=(0,), mode="exclusive"):
        return {
            "username": user, "mode": mode, "gpus": list(gpus),
            "start_at": (T0 + timedelta(hours=start_h)).isoformat(),
            "end_at": (T0 + timedelta(hours=end_h)).isoformat(),
        }

    def merge(self, *reservations):
        return merged_bars(reservations, T0 - timedelta(hours=1), T0 + timedelta(hours=24))

    def test_touching_same_owner_and_mode_is_one_bar(self):
        bars = self.merge(self.booking("alice", 0, 2, (3,)), self.booking("alice", 2, 4, (1, 3)))
        by_gpu = {bar[0]: bar for bar in bars}
        self.assertEqual(len(bars), 2)
        self.assertEqual((by_gpu[3][1], by_gpu[3][2]), (T0.astimezone(), (T0 + timedelta(hours=4)).astimezone()))
        self.assertEqual(by_gpu[1][2] - by_gpu[1][1], timedelta(hours=2))

    def test_overlap_is_one_bar(self):
        self.assertEqual(len(self.merge(self.booking("alice", 0, 3), self.booking("alice", 1, 2))), 1)

    def test_gap_stays_two_bars(self):
        self.assertEqual(len(self.merge(self.booking("alice", 0, 1), self.booking("alice", 2, 3))), 2)

    def test_different_owner_stays_two_bars(self):
        self.assertEqual(len(self.merge(self.booking("gbkt1", 0, 2), self.booking("gbkt2", 2, 4))), 2)

    def test_different_mode_stays_two_bars(self):
        self.assertEqual(
            len(self.merge(self.booking("alice", 0, 2), self.booking("alice", 2, 4, mode="shared"))), 2
        )


class UnbookedFromEpisodesTests(unittest.TestCase):
    def test_only_unbooked_episodes_are_listed_sorted(self):
        episodes = [episode("idle", 1, "alice"), episode("unbooked", 5, "gbkt2"), episode("unbooked", 2, "gbkt1")]
        self.assertEqual(
            unbooked_from_episodes(episodes), [UnbookedUse(2, "gbkt1"), UnbookedUse(5, "gbkt2")]
        )

    def test_no_episodes_is_empty(self):
        self.assertEqual(unbooked_from_episodes([]), [])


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
        self.assertEqual(bar_text(reservation(), {}), "bob01")

    def test_mapping_used_and_fallback_to_user_name(self):
        names = load_display_names(self.write('{"bob01": " Bob "}'))
        self.assertEqual(bar_text(reservation(), names), "Bob")
        self.assertEqual(bar_text(reservation("alice01"), names), "alice01")

    def test_bad_files_rejected(self):
        for text in ("[]", "{", '{"a": 1}', '{"a": "  "}', '{"a": null}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                load_display_names(self.write(text))
        with self.assertRaises(ValueError):
            load_display_names(self.write('{"a": "' + "x" * MAX_NAMES_BYTES + '"}'))
        with self.assertRaises(ValueError):
            load_display_names(self.dir / "missing.json")

    def draw(self, reservations, unbooked, now, names=None, gpus=(0, 1, 2)):
        figure, axes = draw_gantt(
            reservations, list(gpus), {}, now - timedelta(hours=2), 48 * 3600, now,
            names, unbooked,
        )
        self.addCleanup(figure.clear)
        return figure, axes

    def texts(self, axes):
        return {item.get_text(): item for item in axes.texts}

    def test_render_draws_names_not_labels(self):
        now = datetime.now(timezone.utc)
        path = self.dir / "chart.png"
        render_gantt(
            path, [reservation()], [0], {}, now - timedelta(hours=1), 7200, now,
            names={"bob01": "Bob"},
        )
        _, axes = self.draw([reservation()], [], now, {"bob01": "Bob"}, gpus=(0,))
        self.assertIn("Bob", self.texts(axes))
        self.assertNotIn("project-x", self.texts(axes))
        self.assertGreater(path.stat().st_size, 0)

    def test_no_booking_column_lists_only_unbooked_users_in_red(self):
        now = datetime.now(timezone.utc)
        uses = [
            UnbookedUse(1, "carol01"), UnbookedUse(1, "x"),
            UnbookedUse(2, "dave01"), UnbookedUse(9, "off-chart"),
        ]
        _, axes = self.draw([reservation()], uses, now, {"carol01": "Carol"})
        red = {t.get_text(): t.get_position()[1] for t in axes.texts if t.get_color() == gantt.UNBOOKED_COLOR}
        self.assertEqual(red, {"Carol, x": 1, "dave01": 2})

    def test_header_cells_share_one_baseline_and_style(self):
        now = datetime.now(timezone.utc)
        _, axes = self.draw([reservation()], [], now)
        texts = self.texts(axes)
        cells = [texts["GPU"], texts["No booking"]] + [
            t for text, t in texts.items() if text.startswith("Reservations \u00b7 updated ")
        ]
        self.assertEqual(len(cells), 3)
        self.assertEqual(len({t.get_position()[1] for t in cells}), 1)
        self.assertEqual({t.get_fontsize() for t in cells}, {gantt.HEADER_FONT_SIZE})
        self.assertEqual(len({t.get_color() for t in cells}), 1)
        self.assertEqual(len({t.get_fontweight() for t in cells}), 1)
        self.assertEqual(axes.get_title(loc="left"), "")

    def test_legend_sits_in_header_row_outside_the_plot_data_region(self):
        now = datetime.now(timezone.utc)
        _, axes = self.draw([reservation()], [], now)
        texts = self.texts(axes)
        header_y = texts["GPU"].get_position()[1]
        for name in ("exclusive", "shared"):
            self.assertEqual(texts[name].get_position()[1], header_y)
            self.assertGreater(texts[name].get_position()[1], 1.0)
            self.assertLessEqual(texts[name].get_position()[0], 1.0)
        self.assertIsNone(axes.get_legend())
        self.assertNotIn("no booking", texts)

    def test_rows_have_full_height_bars_and_centred_row_text(self):
        now = datetime.now(timezone.utc)
        _, axes = self.draw(
            [reservation()], [UnbookedUse(0, "carol01")], now
        )
        bars = [bar for container in axes.containers for bar in container]
        self.assertTrue(bars)
        self.assertEqual({round(bar.get_height(), 3) for bar in bars}, {gantt.ROW_HEIGHT})
        self.assertEqual(self.texts(axes)["carol01"].get_position()[1], 0)
        self.assertEqual(self.texts(axes)["0"].get_position()[1], 0)

    def test_aspect_and_last_tick_label_inside_figure(self):
        now = datetime.now(timezone.utc)
        for gpus in ((0,), tuple(range(10))):
            figure, axes = self.draw([reservation()], [], now, gpus=gpus)
            width, height = figure.get_size_inches()
            self.assertGreaterEqual(width / height, 2.99)
            figure.canvas.draw()
            figure_px = figure.get_figwidth() * figure.dpi
            for label in axes.get_xticklabels():
                if label.get_text():
                    self.assertLessEqual(label.get_window_extent().x1, figure_px)

    def test_stale_monitor_sample_raises(self):
        payload = {"collector": {"state": "stale"}, "fresh": False, "episodes": []}
        with mock.patch("bk.usage_api.UsageQueryService") as service:
            service.return_value.now.return_value = payload
            with self.assertRaisesRegex(ValueError, "stale"):
                load_current_unbooked(mock.Mock())

    def test_fresh_payload_yields_unbooked_users(self):
        payload = {"collector": {}, "fresh": True, "episodes": [episode("unbooked", 3, "gbkt1")]}
        with mock.patch("bk.usage_api.UsageQueryService") as service:
            service.return_value.now.return_value = payload
            self.assertEqual(load_current_unbooked(mock.Mock()), [UnbookedUse(3, "gbkt1")])

    def test_cli_stale_sample_warns_and_leaves_column_empty(self):
        from bk.cli import main as cli_main

        out = self.dir / "c.png"
        env = {"BK_DATA_DIR": str(self.dir / "data"), "BK_GPU_COUNT": "1",
               "BK_GPU_SIM_FILE": str(self.dir / "missing-gpu-simulation.json")}
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(
            gantt, "load_current_unbooked", side_effect=ValueError("monitor sample is stale")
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
