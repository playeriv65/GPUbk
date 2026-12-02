from __future__ import annotations

import os
import pwd

from .models import Actor

# Set by `bk --as USER ...`; honoured only by a broker whose owner made the call.
ACT_AS_ENV = "BK_AS_USER"


def acting_as() -> str | None:
    """Return the username an administrator asked to act for, if any."""
    value = os.environ.get(ACT_AS_ENV, "").strip()
    return value or None


def actor_for_username(username: str) -> Actor:
    try:
        entry = pwd.getpwnam(username)
    except KeyError as exc:
        raise ValueError(f"unknown user: {username}") from exc
    return Actor(uid=int(entry.pw_uid), username=entry.pw_name)


def current_actor() -> Actor:
    """Return the identity this CLI acts for.

    Normally the numeric process UID; with `--as USER` the named user, whose
    authority the broker then checks against its owner UID.
    """
    target = acting_as()
    if target is not None:
        return actor_for_username(target)
    uid = os.getuid()
    try:
        username = pwd.getpwuid(uid).pw_name
    except KeyError:
        username = str(uid)
    return Actor(uid=uid, username=username)
