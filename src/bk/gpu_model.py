# SPDX-License-Identifier: Apache-2.0
"""Select GPUs by model name.

A model filter only narrows the candidate devices: it is translated into request
exclusions, so conflict, memory and host-budget admission still run inside the
locked ledger transaction. Names come from the cached device identity and never
from a live driver sample; a device with an unknown name is never eligible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

from .config import Config
from .device_identity import cached_device_names
from .models import BookingError


@dataclass(frozen=True)
class ModelSelection:
    """Result of applying a model filter to a placement request."""

    model: Optional[str]
    excluded_gpus: Optional[List[int]]
    matching_gpus: List[int]


def models_by_name(config: Config, names: Mapping[int, str]) -> Dict[str, List[int]]:
    """Group enabled GPUs with a known model name by that name."""
    groups: Dict[str, List[int]] = {}
    for gpu in config.enabled_gpus:
        name = names.get(gpu)
        if name:
            groups.setdefault(name, []).append(gpu)
    return groups


def describe_models(config: Config, names: Mapping[int, str]) -> str:
    groups = models_by_name(config, names)
    if not groups:
        return "no GPU model names are known (the device identity cache is unavailable)"
    return "; ".join(
        f"{name!r} on GPU {','.join(map(str, gpus))}"
        for name, gpus in sorted(groups.items())
    )


def matching_gpus(
    config: Config, model: str, names: Mapping[int, str]
) -> List[int]:
    needle = model.casefold()
    return [
        gpu
        for gpu in config.enabled_gpus
        if names.get(gpu) and needle in names[gpu].casefold()
    ]


def apply_model_filter(
    config: Config,
    model: Optional[str],
    *,
    preferred_gpus: Optional[Sequence[int]] = None,
    excluded_gpus: Optional[Sequence[int]] = None,
    count: Optional[int] = None,
    names: Optional[Mapping[int, str]] = None,
) -> ModelSelection:
    """Return request exclusions that restrict automatic placement to ``model``.

    ``model`` is a case-insensitive substring of the device name. Without a model
    the exclusions pass through unchanged. A fixed GPU list must already match.
    """
    excluded = list(excluded_gpus) if excluded_gpus is not None else None
    if model is None:
        return ModelSelection(None, excluded, [])
    text = model.strip()
    if not text:
        raise BookingError("model must not be empty")
    known = names if names is not None else cached_device_names(config)
    matches = matching_gpus(config, text, known)
    if not matches:
        raise BookingError(
            f"no enabled GPU matches model {text!r}; models present: "
            f"{describe_models(config, known)}"
        )
    if preferred_gpus is not None:
        mismatched = [gpu for gpu in preferred_gpus if gpu not in matches]
        if mismatched:
            detail = ", ".join(
                f"GPU {gpu} is {known.get(gpu) or 'unknown'!r}" for gpu in mismatched
            )
            raise BookingError(f"fixed GPU conflicts with model {text!r}: {detail}")
        return ModelSelection(text, excluded, matches)
    already_excluded = set(excluded or ())
    eligible = [gpu for gpu in matches if gpu not in already_excluded]
    if count is not None and count > len(eligible):
        raise BookingError(
            f"only {len(eligible)} enabled GPU(s) match model {text!r} after "
            f"exclusions; request {count}"
        )
    outside = set(range(config.gpu_count)) - set(matches)
    return ModelSelection(text, sorted(already_excluded | outside), matches)


def short_model_labels(names: Mapping[int, str]) -> Dict[int, str]:
    """Drop the words shared by every known model so differing models stay legible.

    The shared head is trimmed only up to the product line: the model number
    (the last shared word with a digit) and the word before it stay, so
    "... PRO 6000 Blackwell Server Edition" becomes "PRO 6000 Server". "Max-Q" already
    implies the workstation variant, so a following "Workstation" is dropped.
    """
    words = {gpu: name.split() for gpu, name in names.items() if name}
    if len({tuple(item) for item in words.values()}) < 2:
        return {gpu: " ".join(item) for gpu, item in words.items()}
    rows = list(words.values())
    head = 0
    while all(len(item) > head + 1 for item in rows) and len(
        {item[head] for item in rows}
    ) == 1:
        head += 1
    numbered = [i for i, word in enumerate(rows[0][:head]) if _has_digit(word)]
    product = rows[0][max(numbered[-1] - 1, 0) : numbered[-1] + 1] if numbered else []
    tail = 0
    while all(len(item) > head + tail + 1 for item in rows) and len(
        {item[-1 - tail] for item in rows}
    ) == 1:
        tail += 1
    labels: Dict[int, str] = {}
    for gpu, item in words.items():
        kept = product + item[head : len(item) - tail]
        if len(kept) > 1 and kept[-1] == "Workstation" and kept[-2] == "Max-Q":
            kept = kept[:-1]
        labels[gpu] = " ".join(kept)
    return labels


def _has_digit(word: str) -> bool:
    return any(char.isdigit() for char in word)
