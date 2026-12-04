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
UNBOOKED_FONT_SIZE = 14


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
    events: Iterable[Mapping[str, object]],
    window_start: datetime,
    now: datetime,
    gap_seconds: float,
) -> list[UnbookedUse]:
    """Spans of unbooked GPU use per GPU and user, from the monitor's usage events.

    A ``process-start`` with status ``unreserved`` opens a span at its timestamp and the
    ``process-stop`` with the same ``key`` closes it; a span without a stop runs to ``now``,
    and a stop without a start in the data begins at ``window_start``. Spans are clipped to
    ``[window_start, now]``, and those of the same user on the same GPU that overlap or
    are at most ``gap_seconds`` apart are merged.
    """
    opened: dict[str, tuple[int, str, datetime]] = {}
    closed: list[tuple[int, str, datetime, datetime]] = []
    stops: dict[str, tuple[int, str, datetime]] = {}
    for event in events:
        kind = event.get("event")
        if kind not in ("process-start", "process-stop") or event.get("status") != "unreserved":
            continue
        gpu = event.get("gpu")
        key = event.get("key")
        if not isinstance(gpu, int) or not key:
            continue
        username = str(event.get("username") or event.get("uid") or "?")
        stamp = parse_iso(str(event["timestamp"])).astimezone()
        if kind == "process-start":
            opened[str(key)] = (gpu, username, stamp)
        else:
            stops[str(key)] = (gpu, username, stamp)
    for key, (gpu, username, stamp) in stops.items():
        begin = opened.pop(key, (gpu, username, window_start))[2]
        closed.append((gpu, username, begin, stamp))
    closed.extend((gpu, username, begin, now) for gpu, username, begin in opened.values())

    per_user: dict[tuple[int, str], list[tuple[datetime, datetime]]] = {}
    for gpu, username, begin, finish in closed:
        begin, finish = max(begin, window_start), min(finish, now)
        if finish > begin:
            per_user.setdefault((gpu, username), []).append((begin, finish))
    gap = timedelta(seconds=gap_seconds)
    merged: list[UnbookedUse] = []
    for (gpu, username), spans in sorted(per_user.items()):
        spans.sort()
        current_start, current_end = spans[0]
        for begin, finish in spans[1:]:
            if begin - current_end <= gap:
                current_end = max(current_end, finish)
            else:
                merged.append(UnbookedUse(gpu, username, current_start, current_end))
                current_start, current_end = begin, finish
        merged.append(UnbookedUse(gpu, username, current_start, current_end))
    return merged


def load_unbooked_intervals(config: "Config", window_start: datetime, now: datetime) -> list[UnbookedUse]:
    """Read the monitor's usage events (all users) and build the unbooked spans."""
    from .usage_api import MAX_QUERY_RECORDS, UsageQueryService

    if window_start >= now:
        return []
    payload = UsageQueryService(config).events(
        start=window_start,
        end=now,
        limit=MAX_QUERY_RECORDS,
        include_workloads=False,
    )
    if payload["truncated"]:
        raise ValueError("usage events exceed the query limit")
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
        labels.append((left, width, rows[use.gpu] + UNBOOKED_CENTER, f"{owner} ({UNBOOKED_LABEL})", True))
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

    Unbooked labels that do not fit their bar run right from its start clear of other unbooked bars, or are dropped.
    """
    from matplotlib import patheffects

    x_min, x_max = axes.get_xlim()
    data_per_px = (x_max - x_min) / axes.get_window_extent().width
    char_px = FONT_SIZE * 0.62 * figure.dpi / 72
    outline = [patheffects.withStroke(linewidth=2.5, foreground="#1d2b4f")]
    unbooked_outline = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    spans: dict[int, list[tuple[float, float]]] = {}
    for left, width, row, _owner, is_unbooked in labels:
        if is_unbooked:
            spans.setdefault(round(row - UNBOOKED_CENTER), []).append((left, left + width))
    for left, width, row, owner, unbooked in labels:
        size = UNBOOKED_FONT_SIZE if unbooked else FONT_SIZE
        text_width = len(owner) * char_px * size / FONT_SIZE * data_per_px
        if not unbooked:
            half = text_width / 2
            x = min(max(left + width / 2, x_min + half), x_max - half)
            align = "center"
        elif text_width <= width:
            x, align = left + width / 2, "center"
        else:
            # Too long for its bar: run the label right from the bar start, but only
            # clear of other unbooked bars; otherwise leave the bar unlabelled.
            x, align = left, "left"
            index = round(row - UNBOOKED_CENTER)
            if left + text_width > x_max or any(
                a < left + text_width and b > left + width and (a, b) != (left, left + width)
                for a, b in spans[index]
            ):
                continue
        axes.text(
            x,
            row,
            owner,
            ha=align,
            va="center",
            fontsize=size,
            color=UNBOOKED_COLOR if unbooked else "white",
            path_effects=unbooked_outline if unbooked else outline,
            zorder=4,
        )
