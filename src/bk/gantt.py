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
FONT_SIZE = 30
FIGURE_DPI = 160
MIN_ASPECT = 3.0
MIN_WIDTH_INCHES = 27.0
MAX_NAMES_BYTES = 64 * 1024
UNBOOKED_LABEL = "no booking"
UNBOOKED_COLOR = "#b03a3a"
UNBOOKED_FILL = "#f6dede"
UNBOOKED_HATCH = "////"
# Hatched bar sits in the lower part of the row; the row spans [-0.4, 0.4] around its index.
UNBOOKED_CENTER = 0.25
UNBOOKED_HEIGHT = 0.3
UNBOOKED_MIN_SECONDS = 600


class UnbookedUse(NamedTuple):
    """One user's merged span of GPU use that no booking covered."""

    gpu: int
    username: str
    start: datetime
    end: datetime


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


def unbooked_intervals(
    samples: Iterable[Mapping[str, object]],
    window_start: datetime,
    now: datetime,
    gap_seconds: float,
    min_seconds: float = UNBOOKED_MIN_SECONDS,
) -> list[UnbookedUse]:
    """Spans of unbooked GPU use per GPU and user, from the monitor's usage samples.

    Each sample record covers ``[window_start, window_end)`` for one user on one GPU with
    a booking ``status``. A window is unbooked when it has an ``unreserved`` or
    ``wrong-gpu`` record for that user and GPU and no ``ok`` record, so a span ends where
    a booking starts covering the process. Windows are clipped to ``[window_start, now]``,
    windows at most ``gap_seconds`` apart merge, and merged spans shorter than
    ``min_seconds`` are dropped.
    """
    covered: set[tuple[int, str, str, str]] = set()
    unbooked: dict[tuple[int, str, str, str], tuple[datetime, datetime]] = {}
    for record in samples:
        gpu = record.get("gpu")
        status = record.get("status")
        if not isinstance(gpu, int) or status not in ("ok", "unreserved", "wrong-gpu"):
            continue
        username = str(record.get("username") or record.get("uid") or "?")
        key = (gpu, username, str(record["window_start"]), str(record["window_end"]))
        if status == "ok":
            covered.add(key)
        else:
            unbooked[key] = (
                parse_iso(key[2]).astimezone(),
                parse_iso(key[3]).astimezone(),
            )
    per_user: dict[tuple[int, str], list[tuple[datetime, datetime]]] = {}
    for key, (begin, finish) in unbooked.items():
        begin, finish = max(begin, window_start), min(finish, now)
        if key not in covered and finish > begin:
            per_user.setdefault(key[:2], []).append((begin, finish))
    gap = timedelta(seconds=gap_seconds)
    minimum = timedelta(seconds=min_seconds)
    merged: list[UnbookedUse] = []
    for (gpu, username), spans in sorted(per_user.items()):
        spans.sort()
        runs = [list(spans[0])]
        for begin, finish in spans[1:]:
            if begin - runs[-1][1] <= gap:
                runs[-1][1] = max(runs[-1][1], finish)
            else:
                runs.append([begin, finish])
        merged.extend(
            UnbookedUse(gpu, username, begin, finish)
            for begin, finish in runs
            if finish - begin >= minimum
        )
    return merged


def load_unbooked_intervals(config: "Config", window_start: datetime, now: datetime) -> list[UnbookedUse]:
    """Read the monitor's per-minute usage samples (all users) and build the unbooked spans."""
    from .usage_api import MAX_QUERY_RECORDS, UsageQueryService

    if window_start >= now:
        return []
    payload = UsageQueryService(config).samples(
        start=window_start,
        end=now,
        resolution="1m",
        limit=MAX_QUERY_RECORDS,
        include_workloads=False,
    )
    if payload["truncated"]:
        raise ValueError("usage samples exceed the query limit")
    return unbooked_intervals(
        payload["records"], window_start.astimezone(), now.astimezone(), config.monitor_interval_seconds
    )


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
    ``unbooked`` spans are drawn as hatched bars in the lower part of their GPU's row,
    labelled "<name> (no booking)".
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
    labels: list[tuple] = []
    height = 0.75 * len(gpus) + 1.4
    width = max(MIN_WIDTH_INCHES, MIN_ASPECT * height)
    figure, axes = plt.subplots(figsize=(width, height), dpi=FIGURE_DPI)
    unbooked = list(unbooked)
    has_unbooked = any(use.gpu in rows for use in unbooked)
    for reservation in reservations:
        bar_start = max(parse_iso(reservation["start_at"]).astimezone(), local_start)
        bar_end = min(parse_iso(reservation["end_at"]).astimezone(), end)
        if bar_end <= bar_start:
            continue
        owner = bar_text(reservation, names or {})
        color = MODE_COLORS.get(str(reservation.get("mode")), "#888888")
        for gpu in reservation.get("gpus", []):
            if gpu not in rows:
                continue
            left = mdates.date2num(bar_start)
            width = mdates.date2num(bar_end) - left
            axes.barh(
                rows[gpu],
                width,
                left=left,
                height=ROW_HEIGHT,
                color=color,
                edgecolor="white",
                linewidth=1,
            )
            labels.append((left, width, rows[gpu], owner, False))
    for use in unbooked:
        use_start = max(use.start.astimezone(), local_start)
        use_end = min(use.end.astimezone(), end, now.astimezone())
        if use.gpu not in rows or use_end <= use_start:
            continue
        left = mdates.date2num(use_start)
        width = mdates.date2num(use_end) - left
        axes.barh(
            rows[use.gpu] + UNBOOKED_CENTER,
            width,
            left=left,
            height=UNBOOKED_HEIGHT,
            facecolor=UNBOOKED_FILL,
            edgecolor=UNBOOKED_COLOR,
            hatch=UNBOOKED_HATCH,
            linewidth=1,
            zorder=3,
        )
        owner = names.get(use.username, use.username) if names else use.username
        labels.append((left, width, rows[use.gpu] + UNBOOKED_CENTER, owner, True))
    axes.axvline(mdates.date2num(now.astimezone()), color="#d43c3c", linewidth=1.5)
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
    if has_unbooked:
        handles.append(
            plt.Rectangle(
                (0, 0), 1, 1, facecolor=UNBOOKED_FILL, edgecolor=UNBOOKED_COLOR, hatch=UNBOOKED_HATCH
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
    """Centre each owner on its bar; an outline keeps text that overflows readable.

    An unbooked label (same font size) is centred on its hatched bar when it fits and does
    not collide with another label on the row; otherwise it goes right of the bar's end, or
    is dropped when that would collide too. Neither may cover another unbooked bar.
    """
    from matplotlib import patheffects

    x_min, x_max = axes.get_xlim()
    data_per_px = (x_max - x_min) / axes.get_window_extent().width
    char_px = FONT_SIZE * 0.62 * figure.dpi / 72
    outline = [patheffects.withStroke(linewidth=2.5, foreground="#1d2b4f")]
    taken: dict[int, list[tuple[float, float]]] = {}

    bars: dict[int, list[tuple[float, float]]] = {}
    for left, width, row, _owner, unbooked in labels:
        if unbooked:
            bars.setdefault(round(row - UNBOOKED_CENTER), []).append((left, left + width))

    def free(index: int, low: float, high: float, own: tuple[float, float]) -> bool:
        others = [bar for bar in bars.get(index, []) if bar != own]
        return all(high <= a or low >= b for a, b in [*taken.get(index, []), *others])

    def draw(row: float, x: float, owner: str, align: str, color: str) -> None:
        axes.text(
            x, row, owner, ha=align, va="center", fontsize=FONT_SIZE, color=color,
            path_effects=outline, zorder=4,
        )

    for left, width, row, owner, unbooked in sorted(labels, key=lambda item: item[4]):
        text_width = len(owner) * char_px * data_per_px
        if not unbooked:
            half = text_width / 2
            x = min(max(left + width / 2, x_min + half), x_max - half)
            taken.setdefault(round(row), []).append((x - half, x + half))
            draw(row, x, owner, "center", "white")
            continue
        index = round(row - UNBOOKED_CENTER)
        centre = left + width / 2
        if text_width <= width and free(index, centre - text_width / 2, centre + text_width / 2, (left, left + width)):
            low, x, align = centre - text_width / 2, centre, "center"
        else:
            low = left + width + char_px * data_per_px / 4
            x, align = low, "left"
            if low + text_width > x_max or not free(index, low, low + text_width, (left, left + width)):
                continue
        taken.setdefault(index, []).append((low, low + text_width))
        draw(row, x, owner, align, UNBOOKED_COLOR)
