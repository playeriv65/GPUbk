"""Render reservations as a Gantt chart image (optional ``chart`` extra)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from .timeparse import parse_iso

MODE_COLORS = {"exclusive": "#3b6fd8", "shared": "#3aa76d"}
ROW_HEIGHT = 0.8
FONT_SIZE = 30
FIGURE_DPI = 160
MIN_ASPECT = 3.0
MIN_WIDTH_INCHES = 27.0
MAX_NAMES_BYTES = 64 * 1024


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
) -> Path:
    """Draw one row per GPU (labelled by index and distinguishing model) and one bar per reservation overlapping the window.

    Bars are labelled by the owner's user name, or ``names[user name]`` when given.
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
    labels: list[tuple[float, float, int, str]] = []
    height = 0.75 * len(gpus) + 1.4
    width = max(MIN_WIDTH_INCHES, MIN_ASPECT * height)
    figure, axes = plt.subplots(figsize=(width, height), dpi=FIGURE_DPI)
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
            labels.append((left, width, rows[gpu], owner))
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
    axes.legend(
        handles,
        list(MODE_COLORS),
        loc="upper right",
        fontsize=FONT_SIZE - 1,
        frameon=False,
        bbox_to_anchor=(1, 1.07),
        ncol=2,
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
    for left, width, row, owner in labels:
        half = len(owner) * char_px / 2 * data_per_px
        x = min(max(left + width / 2, x_min + half), x_max - half)
        axes.text(
            x,
            row,
            owner,
            ha="center",
            va="center",
            fontsize=FONT_SIZE,
            color="white",
            path_effects=outline,
        )
