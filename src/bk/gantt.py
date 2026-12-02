"""Render reservations as a Gantt chart image (optional ``chart`` extra)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from .timeparse import parse_iso

MODE_COLORS = {"exclusive": "#3b6fd8", "shared": "#3aa76d"}
ROW_HEIGHT = 0.8
FONT_SIZE = 13


def render_gantt(
    path: Path,
    reservations: Iterable[dict],
    gpus: Sequence[int],
    model_labels: Mapping[int, str],
    start: datetime,
    window_seconds: int,
    now: datetime,
    title: Optional[str] = None,
) -> Path:
    """Draw one row per GPU and one bar per reservation overlapping the window."""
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
    figure, axes = plt.subplots(figsize=(9, 0.62 * len(gpus) + 1.4), dpi=220)
    for reservation in reservations:
        bar_start = max(parse_iso(reservation["start_at"]).astimezone(), local_start)
        bar_end = min(parse_iso(reservation["end_at"]).astimezone(), end)
        if bar_end <= bar_start:
            continue
        owner = str(reservation.get("label") or reservation.get("username", "?"))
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
    axes.set_yticklabels(
        [
            f"GPU {gpu}  {_short_model(model_labels.get(gpu, ''))}".rstrip()
            for gpu in gpus
        ],
        fontsize=FONT_SIZE,
    )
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
        bbox_to_anchor=(1, 1.1),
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


def _short_model(label: str) -> str:
    """First word of the model label ("Max-Q Workstation" -> "Max-Q")."""
    return label.split()[0] if label.strip() else ""


def _place_labels(figure, axes, labels) -> None:
    """Write each owner inside its bar, or beside it when the bar is too short."""
    x_min, x_max = axes.get_xlim()
    axes_width_px = axes.get_window_extent().width
    char_px = FONT_SIZE * 0.62 * figure.dpi / 72
    for left, width, row, owner in labels:
        text_px = len(owner) * char_px + 8
        if width / (x_max - x_min) * axes_width_px >= text_px:
            x, align, color = left + width / 2, "center", "white"
        elif left + width + text_px / axes_width_px * (x_max - x_min) <= x_max:
            x, align, color = left + width, "left", "#222222"
            owner = f" {owner}"
        else:
            x, align, color = left, "right", "#222222"
            owner = f"{owner} "
        axes.text(x, row, owner, ha=align, va="center", fontsize=FONT_SIZE, color=color)
