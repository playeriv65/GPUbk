"""Render reservations as a Gantt chart image (optional ``chart`` extra)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, NamedTuple, Optional, Sequence

from .timeparse import parse_iso

if TYPE_CHECKING:
    from .config import Config

MODE_COLORS = {"exclusive": "#3b6fd8", "shared": "#3aa76d"}
ROW_HEIGHT = 0.8
ROW_INCHES = 0.75
FONT_SIZE = 30
HEADER_FONT_SIZE = 24
FIGURE_DPI = 160
MIN_ASPECT = 3.0
MIN_WIDTH_INCHES = 27.0
MAX_NAMES_BYTES = 64 * 1024
# Layout in pixels at FIGURE_DPI.
CELL_PAD_PX = 16
MARGIN_PX = 4
HEADER_PX = 84
TICK_AREA_PX = 200
# Colours: one grey for rules and dividers, lighter greys for bands and gridlines.
TEXT_COLOR = "#222222"
HEADER_COLOR = "#6a6a6a"
UNBOOKED_COLOR = "#c02020"
RULE_COLOR = "#bdbdbd"
BAND_COLOR = "#f3f3f3"
GRID_COLOR = "#e3e3e3"
# The newest per-minute sample window must end this close to the monitor's last sample.
MAX_SAMPLE_LAG_SECONDS = 120


class UnbookedUse(NamedTuple):
    """A user running on a GPU that no booking of theirs covers, in the latest sample."""

    gpu: int
    username: str


def load_display_names(path: Path) -> dict[str, str]:
    """Read a JSON object mapping Linux user name to the name shown on the chart."""
    target = Path(path)
    try:
        with target.open("rb") as stream:
            raw = stream.read(MAX_NAMES_BYTES + 1)
    except OSError as exc:
        raise ValueError(f"cannot read --names file {target}: {exc.strerror or exc}") from exc
    if len(raw) > MAX_NAMES_BYTES:
        raise ValueError(f"--names file exceeds {MAX_NAMES_BYTES} bytes: {target}")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"--names file is not valid JSON: {target}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"--names file must be a JSON object of user name to display name: {target}")
    for user, display in document.items():
        if not isinstance(display, str) or not display.strip():
            raise ValueError(f"--names entry for {user!r} must be a non-empty string: {target}")
    return {user: display.strip() for user, display in document.items()}


def bar_text(reservation: Mapping[str, object], names: Mapping[str, str]) -> str:
    """Owner shown on a bar; the booking label is never used."""
    username = str(reservation.get("username") or "?")
    return names.get(username, username)


def merged_bars(
    reservations: Iterable[Mapping[str, object]], window_start: datetime, window_end: datetime
) -> list[tuple[int, datetime, datetime, str, str]]:
    """(gpu, start, end, username, mode) bars clipped to the window.

    Per (gpu, username, mode), intervals that touch or overlap become one bar.
    """
    spans: dict[tuple[int, str, str], list[tuple[datetime, datetime]]] = {}
    for reservation in reservations:
        start = max(parse_iso(str(reservation["start_at"])).astimezone(), window_start)
        end = min(parse_iso(str(reservation["end_at"])).astimezone(), window_end)
        if end <= start:
            continue
        username = str(reservation.get("username") or "?")
        for gpu in reservation.get("gpus", []):  # type: ignore[attr-defined]
            spans.setdefault((gpu, username, str(reservation.get("mode"))), []).append((start, end))
    bars = []
    for (gpu, username, mode), items in spans.items():
        items.sort()
        cur_start, cur_end = items[0]
        for start, end in items[1:]:
            if start <= cur_end:
                cur_end = max(cur_end, end)
            else:
                bars.append((gpu, cur_start, cur_end, username, mode))
                cur_start, cur_end = start, end
        bars.append((gpu, cur_start, cur_end, username, mode))
    return bars


def current_unbooked(
    samples: Iterable[Mapping[str, object]],
    sampled_at: datetime,
    holders: Iterable[tuple[int, str]],
    max_lag_seconds: float = MAX_SAMPLE_LAG_SECONDS,
) -> list[UnbookedUse]:
    """Users running on a GPU in the latest per-minute usage sample with no booking there now.

    ``samples`` are usage-sample records (``window_start``/``window_end``, ``gpu``,
    ``username``, ``status``, ``active_sample_count``); a row counts as running only when
    ``active_sample_count`` > 0, because the monitor also writes an empty per-minute row for
    every reservation holder; ``sampled_at`` is the monitor's last sample time;
    ``holders`` are the (GPU, user name) pairs of reservations active now. Only the newest
    window counts, and only when it ends within ``max_lag_seconds`` of ``sampled_at`` (an
    older one means nothing ran since). Whether a user is booked is decided from
    ``holders``, not from the sample's stored status, so a booking made after the sample
    clears the user at once.
    """
    records = [
        (parse_iso(str(item["window_end"])), item)
        for item in samples
        if isinstance(item.get("gpu"), int)
        and item.get("status") in ("ok", "unreserved", "wrong-gpu")
    ]
    if not records:
        return []
    newest = max(end for end, _ in records)
    if (sampled_at - newest).total_seconds() > max_lag_seconds:
        return []
    booked = set(holders)
    running = {
        (int(item["gpu"]), str(item.get("username") or item.get("uid") or "?"))
        for end, item in records
        if end == newest and int(item.get("active_sample_count") or 0) > 0
    }
    return [UnbookedUse(*key) for key in sorted(running - booked)]


def current_holders(reservations: Iterable[Mapping[str, object]], now: datetime) -> set[tuple[int, str]]:
    """(GPU, user name) pairs of reservations that cover ``now``."""
    return {
        (int(gpu), str(item.get("username") or "?"))
        for item in reservations
        if parse_iso(str(item["start_at"])) <= now < parse_iso(str(item["end_at"]))
        for gpu in item.get("gpus") or ()
    }


def load_current_unbooked(
    config: "Config", now: datetime, reservations: Iterable[Mapping[str, object]]
) -> list[UnbookedUse]:
    """Read the monitor's recent per-minute usage samples (all users) for current unbooked use."""
    from .usage_api import UsageQueryService

    payload = UsageQueryService(config).samples(
        start=now - timedelta(minutes=10),
        end=now,
        resolution="1m",
        include_workloads=False,
    )
    collector = payload["collector"]
    if not collector.get("fresh"):
        raise ValueError(f"monitor sample is stale ({collector.get('state', 'unknown')})")
    return current_unbooked(
        payload["records"], parse_iso(collector["sampled_at"]), current_holders(reservations, now)
    )


def render_gantt(
    path: Path,
    reservations: Iterable[dict],
    gpus: Sequence[int],
    model_labels: Mapping[int, str],
    start: datetime,
    window_seconds: int,
    now: datetime,
    names: Optional[Mapping[str, str]] = None,
    unbooked: Iterable[UnbookedUse] = (),
) -> Path:
    """Draw the chart: one header row, then one row per GPU, as a three-column table.

    Columns are the GPU (index and distinguishing model), "No booking" (red user names
    running there right now without a booking, from ``unbooked``) and the timeline with one
    bar per reservation overlapping the window. Bars are labelled by the owner's user name,
    or ``names[user name]`` when given.
    """
    import matplotlib.pyplot as plt

    figure, _axes = draw_gantt(
        reservations, gpus, model_labels, start, window_seconds, now, names, unbooked
    )
    path = Path(path)
    figure.savefig(path, format="png")
    plt.close(figure)
    return path


def draw_gantt(
    reservations: Iterable[dict],
    gpus: Sequence[int],
    model_labels: Mapping[int, str],
    start: datetime,
    window_seconds: int,
    now: datetime,
    names: Optional[Mapping[str, str]] = None,
    unbooked: Iterable[UnbookedUse] = (),
):
    """Build the chart figure; returns ``(figure, timeline axes)``."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.transforms import blended_transform_factory
    except ImportError as exc:
        raise ValueError(
            "bk timeline --png needs the chart extra: gpubk[chart]"
        ) from exc

    names = names or {}
    local_start = start.astimezone()
    end = local_start + timedelta(seconds=window_seconds)
    rows = {gpu: position for position, gpu in enumerate(gpus)}
    count = len(gpus)
    labels = row_labels(gpus, model_labels)
    red: dict[int, list[str]] = {}
    for use in unbooked:
        if use.gpu in rows:
            red.setdefault(rows[use.gpu], []).append(names.get(use.username, use.username))
    red_text = {row: ", ".join(users) for row, users in red.items()}

    height = ROW_INCHES * count + 1.4
    width = max(MIN_WIDTH_INCHES, MIN_ASPECT * height)
    figure, axes = plt.subplots(figsize=(width, height), dpi=FIGURE_DPI)
    figure_w, figure_h = figure.get_figwidth() * FIGURE_DPI, figure.get_figheight() * FIGURE_DPI
    renderer = figure.canvas.get_renderer()

    def text_px(text: str, size: float) -> float:
        probe = figure.text(0, 0, text, fontsize=size)
        extent = probe.get_window_extent(renderer).width
        probe.remove()
        return extent

    # Column widths: the label cells (and the header text over them) plus padding.
    gpu_col = max(text_px(text, FONT_SIZE) for text in [*labels, "GPU"]) + 2 * CELL_PAD_PX
    red_col = (
        max(text_px(text, FONT_SIZE) for text in red_text.values()) if red_text else 0
    )
    red_col = max(red_col, text_px("No booking", HEADER_FONT_SIZE)) + 2 * CELL_PAD_PX
    # Keep the last tick label ("Sat 21:00") inside the figure.
    right_px = text_px("00:00", FONT_SIZE - 1) / 2 + CELL_PAD_PX
    left_px = MARGIN_PX + gpu_col + red_col
    axes.set_position(
        [
            left_px / figure_w,
            TICK_AREA_PX / figure_h,
            1 - (left_px + right_px) / figure_w,
            1 - (TICK_AREA_PX + HEADER_PX) / figure_h,
        ]
    )
    axes_w = axes.get_position().width * figure_w
    axes_h = axes.get_position().height * figure_h

    def frac(px: float) -> float:
        """Figure pixels from the left edge as an axes-fraction x."""
        return (px - left_px) / axes_w

    data_tr = blended_transform_factory(axes.transAxes, axes.transData)
    axes_tr = axes.transAxes
    table_left, red_left, right = frac(MARGIN_PX), frac(MARGIN_PX + gpu_col), 1.0
    header_top = 1 + HEADER_PX / axes_h
    header_mid = 1 + HEADER_PX / 2 / axes_h
    pad = CELL_PAD_PX / axes_w

    # Zebra rows from row 1 across all three columns, behind everything.
    for row in range(1, count, 2):
        axes.add_patch(
            Rectangle(
                (table_left, row - 0.5), right - table_left, 1, transform=data_tr,
                facecolor=BAND_COLOR, edgecolor="none", clip_on=False, zorder=0.2,
            )
        )
    # One rule colour: the header rule across the full width and the column dividers.
    rule = {"color": RULE_COLOR, "linewidth": 1.0, "clip_on": False, "zorder": 0.6,
            "solid_capstyle": "butt"}
    axes.plot([table_left, right], [-0.5, -0.5], transform=data_tr, **rule)
    for x in (red_left, 0.0):
        axes.plot([x, x], [0.0, header_top], transform=axes_tr, **rule)

    # Booking bars, full row height.
    bar_labels: list[tuple[float, float, int, str]] = []
    for gpu, bar_start, bar_end, username, mode in merged_bars(reservations, local_start, end):
        if gpu not in rows:
            continue
        left = mdates.date2num(bar_start)
        span = mdates.date2num(bar_end) - left
        axes.barh(
            rows[gpu], span, left=left, height=ROW_HEIGHT,
            color=MODE_COLORS.get(mode, "#888888"), edgecolor="white", linewidth=1,
        )
        bar_labels.append((left, span, rows[gpu], names.get(username, username)))
    axes.axvline(mdates.date2num(now.astimezone()), color="#d43c3c", linewidth=1.5)

    # Row text, all on the exact row centre.
    for row, label in enumerate(labels):
        axes.text(table_left + pad, row, label, transform=data_tr, ha="left",
                  va="center_baseline", fontsize=FONT_SIZE, color=TEXT_COLOR, clip_on=False)
        if row in red_text:
            axes.text(red_left + pad, row, red_text[row], transform=data_tr, ha="left",
                      va="center_baseline", fontsize=FONT_SIZE, color=UNBOOKED_COLOR,
                      clip_on=False)

    # Header cells on one baseline, same size, weight and colour.
    def header(x: float, text: str, ha: str = "left") -> None:
        axes.text(x, header_mid, text, transform=axes_tr, ha=ha, va="center_baseline",
                  fontsize=HEADER_FONT_SIZE, fontweight="normal", color=HEADER_COLOR,
                  clip_on=False)

    header(table_left + pad, "GPU")
    header(red_left + pad, "No booking")
    header(pad, f"Reservations \u00b7 updated {now.astimezone():%m-%d %H:%M}")
    # Legend in the header row, right-aligned to the timeline's right edge.
    swatch_w, swatch_h, gap = 30, 18, 20
    x = right - pad
    for name, color in reversed(list(MODE_COLORS.items())):
        header(x, name, ha="right")
        x -= (text_px(name, HEADER_FONT_SIZE) + gap) / axes_w
        axes.add_patch(
            Rectangle(
                (x - swatch_w / axes_w, header_mid - swatch_h / 2 / axes_h),
                swatch_w / axes_w, swatch_h / axes_h, transform=axes_tr,
                facecolor=color, edgecolor="none", clip_on=False,
            )
        )
        x -= (swatch_w + 2 * gap) / axes_w

    axes.set_yticks([])
    axes.set_ylim(count - 0.5, -0.5)
    axes.set_xlim(mdates.date2num(local_start), mdates.date2num(end))
    axes.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%H:%M", tz=local_start.tzinfo))
    axes.xaxis.set_major_locator(
        mdates.HourLocator(interval=max(1, window_seconds // 3600 // 6), tz=local_start.tzinfo)
    )
    axes.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(RULE_COLOR)
    axes.tick_params(axis="x", labelsize=FONT_SIZE - 1, color=RULE_COLOR)
    _place_labels(figure, axes, bar_labels)
    return figure, axes


def row_labels(gpus: Sequence[int], model_labels: Mapping[int, str]) -> list[str]:
    """Y-axis labels: the GPU index plus the model words that tell GPUs apart.

    Words present in every non-empty model label are dropped, so "PRO 6000 Server"
    and "PRO 6000 Max-Q" read "0 Server" and "2 Max-Q". Identical or empty labels
    leave the index alone.
    """
    words = {gpu: model_labels.get(gpu, "").split() for gpu in gpus}
    known = [set(item) for item in words.values() if item]
    shared = set.intersection(*known) if known else set()
    return [
        f"{gpu} {' '.join(w for w in words[gpu] if w not in shared)}".rstrip()
        for gpu in gpus
    ]


def _place_labels(figure, axes, labels) -> None:
    """Centre each owner on its bar; an outline keeps text that overflows readable."""
    from matplotlib import patheffects

    x_min, x_max = axes.get_xlim()
    data_per_px = (x_max - x_min) / axes.get_window_extent().width
    char_px = FONT_SIZE * 0.62 * figure.dpi / 72
    outline = [patheffects.withStroke(linewidth=2.5, foreground="#1d2b4f")]
    for left, width, row, owner in labels:
        half = len(owner) * char_px / 2 * data_per_px
        x = min(max(left + width / 2, x_min + half), x_max - half)
        axes.text(
            x, row, owner, ha="center", va="center", fontsize=FONT_SIZE,
            color="white", path_effects=outline,
        )
