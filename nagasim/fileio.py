"""Atomic file writes and the interval text the twin and the setpoints take: a leaf
module (stdlib only), so a study, a viewer or a page writes a file without loading the
twin (D2041)."""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import uuid
from pathlib import Path

__all__ = ["write_text", "write_json", "staged", "parse_interval"]

log = logging.getLogger(__name__)

_INTERVAL = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhd])?\s*$")


def parse_interval(text) -> float:
    """"15m" / "2h" / "90" (seconds) -> seconds."""
    match = _INTERVAL.match(str(text))
    if not match:
        raise ValueError(f"'{text}' is not an interval; write 30s, 15m, 2h or 1d")
    return float(match.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match.group(2) or "s"]


def write_json(path, data) -> None:
    """*data* as the whole content of *path*, or the file as it was (`write_text`)."""
    try:
        text = json.dumps(data, allow_nan=False)
    except (ValueError, TypeError) as exc:
        log.warning("%s could not be written: %r", Path(path).name, exc)
        raise OSError(type(exc).__name__) from None
    write_text(path, text)


def write_text(path, text: str, *, level: int = logging.WARNING) -> None:
    """*text* as the whole content of *path*, or the file as it was: written beside it and
    moved over it, so a reader never sees a part (D267). Raises OSError naming the class
    of what went wrong (it may end in a result, D216); the exception itself is logged, at
    *level* (a caller that has said a refusal already logs its repeats lower)."""
    path = Path(path)
    # A name of this write's own, opened only if new: a second writer on the directory, or
    # what a crashed one left, is never opened. Default permissions (not `mkstemp`'s 600):
    # the reader may be another account's monitor.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # The same bytes on every system (a page pins its script by hash).
        with open(temporary, "x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except (OSError, ValueError) as exc:
        log.log(level, "%s could not be written: %r", path.name, exc)
        try:
            temporary.unlink()
        except OSError:
            pass
        raise OSError(type(exc).__name__) from None


@contextlib.contextmanager
def staged(target):
    """A temporary path beside *target*: the caller writes it (bytes, a copy, a workbook),
    and it replaces *target* when the block ends well; it is gone either way, so a reader
    never sees half a file. Errors are the caller's own (unlike `write_text`)."""
    target = Path(target)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield temporary
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
