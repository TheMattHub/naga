"""A child process that ends when its parent ends (#2290, D2010).

On Windows a killed process does not take its children with it, so engine pool workers and spawn
children outlived a parent that was stopped or whose session was gone. `exit_with_parent` is
called first thing in such a child: a daemon thread waits on the parent's sentinel and ends the
child with `os._exit` (no cleanup: the parent is gone, nobody reads what the child would finish).
"""
from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from multiprocessing.connection import wait

log = logging.getLogger(__name__)
_started = False


def _watch(sentinel) -> None:
    wait([sentinel])
    os._exit(1)


def exit_with_parent() -> None:
    """Start the watcher once per process; a no-op in the main process (no parent)."""
    global _started
    parent = multiprocessing.parent_process()
    if _started or parent is None:
        return
    _started = True
    try:
        threading.Thread(target=_watch, args=(parent.sentinel,), name="exit-with-parent",
                         daemon=True).start()
    except (OSError, ValueError):
        log.warning("could not watch the parent process; this child may outlive it")
