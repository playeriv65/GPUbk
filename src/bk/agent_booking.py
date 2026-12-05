from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

from .fileio import fsync_directory
from .userdirs import xdg_user_directory


AGENT_SETTINGS_SCHEMA_VERSION = "gpubk.agent-settings.v1"
AGENT_BOOKING_MANUAL = "manual"
AGENT_BOOKING_AUTO = "auto"
AGENT_BOOKING_MODES = (AGENT_BOOKING_MANUAL, AGENT_BOOKING_AUTO)
DEFAULT_AGENT_BOOKING_MODE = AGENT_BOOKING_MANUAL
MAX_SETTINGS_BYTES = 4096

# One sentence per mode; context, help and the skill all point at these.
AGENT_BOOKING_RULES = {
    AGENT_BOOKING_MANUAL: (
        "Book, extend, shorten or cancel a reservation only when the user asks you "
        "to. If a task finishes before the booking ends, do not release it; tell "
        "the user once how much booked time remains (until HH:MM) and that you can "
        "release it if they want, then wait. If a task needs a GPU and the user has "
        "no booking, mention once that you can book it with GPUBK if they want."
    ),
    AGENT_BOOKING_AUTO: (
        "The user allows you to book GPUs on your own when a task needs one, and to "
        "release (cancel or shorten) your booking when the work is done and no more "
        "GPU work is planned; tell the user what you booked or released."
    ),
}

# What switching TO the keyed mode does, for the user.
AGENT_BOOKING_SWITCH = {
    AGENT_BOOKING_AUTO: (
        "To let agents book on their own, the user runs `bk agent booking auto`; "
        "agents then book when a task needs a GPU and release when the work is done."
    ),
    AGENT_BOOKING_MANUAL: (
        "To make agents book and release only on request again, the user runs "
        "`bk agent booking manual`; agents then book and release only when the user asks."
    ),
}


def agent_settings_path() -> Path:
    """Per-user client settings; always the real calling user's, never `--as`."""
    return xdg_user_directory("XDG_CONFIG_HOME", ".config") / "gpubk" / "agent.json"


def load_agent_booking_mode(path: Optional[Path] = None) -> str:
    target = path or agent_settings_path()
    if not target.exists():
        return DEFAULT_AGENT_BOOKING_MODE
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"agent settings file is not a regular file: {target}")
    metadata = target.stat()
    if metadata.st_uid != os.geteuid():
        raise ValueError(f"agent settings file is not owned by the current UID: {target}")
    if metadata.st_size > MAX_SETTINGS_BYTES:
        raise ValueError(f"agent settings file exceeds {MAX_SETTINGS_BYTES} bytes: {target}")
    document = json.loads(target.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != AGENT_SETTINGS_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported agent settings file: {target}")
    mode = document.get("booking_mode")
    if mode not in AGENT_BOOKING_MODES:
        raise ValueError(
            f"agent settings booking_mode must be one of {', '.join(AGENT_BOOKING_MODES)}: {target}"
        )
    return mode


def save_agent_booking_mode(mode: str, path: Optional[Path] = None) -> str:
    if mode not in AGENT_BOOKING_MODES:
        raise ValueError(f"agent booking mode must be one of {', '.join(AGENT_BOOKING_MODES)}")
    target = path or agent_settings_path()
    directory = target.parent
    if directory.is_symlink():
        raise ValueError(f"agent settings directory must not be a symlink: {directory}")
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    if directory.stat().st_uid != os.geteuid():
        raise ValueError(f"agent settings directory is not owned by the current UID: {directory}")
    if target.is_symlink():
        raise ValueError(f"agent settings file must not be a symlink: {target}")
    payload = json.dumps(
        {"schema_version": AGENT_SETTINGS_SCHEMA_VERSION, "booking_mode": mode},
        indent=2,
        sort_keys=True,
    ).encode() + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=".agent.", dir=str(directory))
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        fsync_directory(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        temporary.unlink(missing_ok=True)
    return mode


def agent_booking_document(path: Optional[Path] = None) -> dict:
    """Context block telling an agent whether it may book on its own."""
    mode = load_agent_booking_mode(path)
    other = _other(mode)
    return {
        "mode": mode,
        "rule": AGENT_BOOKING_RULES[mode],
        "change": AGENT_BOOKING_SWITCH[other],
        "switch_command": f"bk agent booking {other}",
    }


def _other(mode: str) -> str:
    return AGENT_BOOKING_AUTO if mode == AGENT_BOOKING_MANUAL else AGENT_BOOKING_MANUAL
