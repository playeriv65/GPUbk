"""Where this package is installed from.

The repository URL is defined once, as the ``Repository`` project URL in
``pyproject.toml``, and read back from the installed package metadata. GPUBK is
not published to a package index, so an install or upgrade must always name the
repository explicitly; a bare ``gpubk`` requirement would resolve to an
unrelated project on PyPI.
"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path

from .models import BookingError

DISTRIBUTION = "gpubk"
REPOSITORY_LABEL = "Repository"
DEFAULT_REF = "main"


def repository_url() -> str:
    """Return the ``Repository`` project URL from the installed metadata."""
    try:
        entries = metadata.metadata(DISTRIBUTION).get_all("Project-URL") or []
    except metadata.PackageNotFoundError as exc:
        raise BookingError(
            f"package metadata for {DISTRIBUTION} is missing; "
            "reinstall GPUBK from its repository before updating"
        ) from exc
    for entry in entries:
        label, _, url = entry.partition(",")
        if label.strip() == REPOSITORY_LABEL and url.strip():
            return url.strip().rstrip("/")
    raise BookingError(
        f"the installed {DISTRIBUTION} metadata has no {REPOSITORY_LABEL} project URL; "
        "reinstall GPUBK from its repository before updating"
    )


def extras_suffix(extras: str) -> str:
    return "" if extras == "none" else f"[{extras}]"


def git_source(ref: str = DEFAULT_REF) -> str:
    return f"git+{repository_url()}@{ref}"


def git_requirement(extras: str, ref: str = DEFAULT_REF) -> str:
    """A direct reference to the repository, never a bare package name."""
    return f"{DISTRIBUTION}{extras_suffix(extras)} @ {git_source(ref)}"


def wheel_requirement(extras: str, wheel: Path) -> str:
    return f"{DISTRIBUTION}{extras_suffix(extras)} @ {wheel.resolve().as_uri()}"


def install_hint(extras: str) -> str:
    """A copyable install command for error messages; generic if metadata is missing."""
    try:
        return f"pip install '{git_requirement(extras)}'"
    except BookingError:
        return f"reinstall GPUBK from its repository with the {extras!r} extra"

