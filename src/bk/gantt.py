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
SPLIT_ROW_INCHES = 1.3
FONT_SIZE = 30
FIGURE_DPI = 160
MIN_ASPECT = 3.0
MIN_WIDTH_INCHES = 27.0
MAX_NAMES_BYTES = 64 * 1024
UNBOOKED_LABEL = "no booking"
UNBOOKED_COLOR = "#f4b6b6"
UNBOOKED_EDGE = "#d03030"
UNBOOKED_LINEWIDTH = 2
# Current unbooked use has no known end; it is drawn as a block of this length from now.
UNBOOKED_BLOCK_SECONDS = 6 * 3600
# A split row gives bookings the top half and the unbooked block the bottom half.
SPLIT_HEIGHT = ROW_HEIGHT / 2 - 0.02
SPLIT_OFFSET = ROW_HEIGHT / 4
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


def current_unbooked(
    samples: Iterable[Mapping[str, object]],
    sampled_at: datetime,
    max_lag_seconds: float = MAX_SAMPLE_LAG_SECONDS,
) -> list[UnbookedUse]:
    """Users unbooked on a GPU in the latest per-minute usage sample window.

    ``samples`` are usage-sample records (``window_start``/``window_end``, ``gpu``,
    ``username``, ``status``); ``sampled_at`` is the monitor's last sample time. Only the
    newest window counts, and only when it ends within ``max_lag_seconds`` of
    ``sampled_at`` (an older one means nothing ran since). A user is unbooked on a GPU
    when that window has an ``unreserved`` or ``wrong-gpu`` record and no ``ok`` record.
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
    booked: set[tuple[int, str]] = set()
    unbooked: set[tuple[int, str]] = set()
    for end, item in records:
        if end != newest:
            continue
        key = (int(item["gpu"]), str(item.get("username") or item.get("uid") or "?"))
        (booked if item["status"] == "ok" else unbooked).add(key)
    return [UnbookedUse(*key) for key in sorted(unbooked - booked)]


def load_current_unbooked(config: "Config", now: datetime) -> list[UnbookedUse]:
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
    return current_unbooked(payload["records"], parse_iso(collector["sampled_at"]))


def render_gantt(
    path: Path,
    reservations: Iterable[dict],
    gpus: Sequence[int],
    model_labels: Mapping[int, str],
    start: datetime,
    window_seconds: int,
    now: datetime,
    title: Optional[str] = None,
    names: Optional[Mapping[str, str]] = None,
    unbooked: Iterable[UnbookedUse] = (),
) -> Path:
    """Draw one row per GPU (labelled by index and distinguishing model) and one bar per reservation overlapping the window.

    Bars are labelled by the owner's user name, or ``names[user name]`` when given.
    Each GPU in ``unbooked`` gets a "no booking" block from ``now`` for
    ``UNBOOKED_BLOCK_SECONDS``, labelled with the users' names. A row whose bookings
    overlap that block is split: bookings take the top half, the block the bottom half.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError(
            "bk timeline --png needs the chart extra: gpubk[chart]"
        ) from exc

    local_start = start.astimezone()
    end = local_start + timedelta(seconds=window_seconds)
    rows = {gpu: position for position, gpu in enumerate(gpus)}
    labels: list[tuple[float, float, float, str]] = []
    local_now = now.astimezone()
    bars = []
    for reservation in reservations:
        bar_start = max(parse_iso(reservation["start_at"]).astimezone(), local_start)
        bar_end = min(parse_iso(reservation["end_at"]).astimezone(), end)
        if bar_end <= bar_start:
            continue
        owner = bar_text(reservation, names or {})
        color = MODE_COLORS.get(str(reservation.get("mode")), "#888888")
        bars.extend(
            (rows[gpu], bar_start, bar_end, owner, color)
            for gpu in reservation.get("gpus", [])
            if gpu in rows
        )
    users: dict[int, list[str]] = {}
    for use in unbooked:
        if use.gpu in rows:
            users.setdefault(rows[use.gpu], []).append(
                names.get(use.username, use.username) if names else use.username
            )
    block_start = max(local_now, local_start)
    block_end = min(local_now + timedelta(seconds=UNBOOKED_BLOCK_SECONDS), end)
    if block_end <= block_start:
        users = {}
    split = {
        row
        for row, bar_start, bar_end, _owner, _color in bars
        if row in users and bar_start < block_end and bar_end > block_start
    }
    # Each half of a split row must fit a label of the usual font size.
    height = (SPLIT_ROW_INCHES if split else ROW_INCHES) * len(gpus) + 1.4
    width = max(MIN_WIDTH_INCHES, MIN_ASPECT * height)
    figure, axes = plt.subplots(figsize=(width, height), dpi=FIGURE_DPI)
    for row, bar_start, bar_end, owner, color in bars:
        centre = row - SPLIT_OFFSET if row in split else row
        left = mdates.date2num(bar_start)
        span = mdates.date2num(bar_end) - left
        axes.barh(
            centre,
            span,
            left=left,
            height=SPLIT_HEIGHT if row in split else ROW_HEIGHT,
            color=color,
            edgecolor="white",
            linewidth=1,
        )
        labels.append((left, span, centre, owner))
    for row, owners in sorted(users.items()):
        centre = row + SPLIT_OFFSET if row in split else row
        left = mdates.date2num(block_start)
        span = mdates.date2num(block_end) - left
        axes.barh(
            centre,
            span,
            left=left,
            height=SPLIT_HEIGHT if row in split else ROW_HEIGHT,
            facecolor=UNBOOKED_COLOR,
            edgecolor=UNBOOKED_EDGE,
            linestyle="--",
            linewidth=UNBOOKED_LINEWIDTH,
        )
        labels.append((left, span, centre, ", ".join(owners)))
    axes.axvline(mdates.date2num(local_now), color="#d43c3c", linewidth=1.5)
    axes.set_yticks(range(len(gpus)))
    axes.set_yticklabels(row_labels(gpus, model_labels), fontsize=FONT_SIZE)
    axes.set_ylim(len(gpus) - 0.5, -0.5)
    axes.set_xlim(mdates.date2num(local_start), mdates.date2num(end))
    axes.xaxis.set_major_formatter(
        mdates.DateFormatter("%a\n%H:%M", tz=local_start.tzinfo)
    )
    axes.xaxis.set_major_locator(
        mdates.HourLocator(
            interval=max(1, window_seconds // 3600 // 6), tz=local_start.tzinfo
        )
    )
    axes.grid(axis="x", color="#e5e5e5")
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color) for color in MODE_COLORS.values()
    ]
    legend_names = list(MODE_COLORS)
    if users:
        handles.append(
            plt.Rectangle(
                (0, 0),
                1,
                1,
                facecolor=UNBOOKED_COLOR,
                edgecolor=UNBOOKED_EDGE,
                linestyle="--",
                linewidth=UNBOOKED_LINEWIDTH,
            )
        )
        legend_names.append(UNBOOKED_LABEL)
    axes.legend(
        handles,
        legend_names,
        loc="upper right",
        fontsize=FONT_SIZE - 1,
        frameon=False,
        bbox_to_anchor=(1, 1.07),
        ncol=len(legend_names),
    )
    axes.set_title(
        title or f"GPU reservations, updated {now.astimezone():%m-%d %H:%M}",
        loc="left",
        fontsize=FONT_SIZE + 1,
    )
    axes.tick_params(axis="x", labelsize=FONT_SIZE - 1)
    figure.autofmt_xdate(rotation=0, ha="center")
    figure.tight_layout()
    _place_labels(figure, axes, labels)
    path = Path(path)
    figure.savefig(path, format="png")
    plt.close(figure)
    return path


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
    for left, width, y, owner in labels:
        half = len(owner) * char_px / 2 * data_per_px
        x = min(max(left + width / 2, x_min + half), x_max - half)
        axes.text(
            x,
            y,
            owner,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color="white",
            path_effects=outline,
        )
