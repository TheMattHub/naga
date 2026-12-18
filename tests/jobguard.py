"""A pytest run that dies with the shell that started it (#2290, D2011), Windows only.

A killed process does not take its children with it on Windows: a stopped agent's `pytest -n 6`
kept running, holding 11 GB, long after its session was gone. The master process joins a Job
Object that kills everything in it when its last handle closes, and a daemon thread waits on the
parent process and `os._exit`s when it ends; the exit closes the handle, so the job kills the
xdist workers, pools and headless browsers, which inherit it. Elsewhere this does nothing.
"""
from __future__ import annotations

import logging
import os
import sys
import threading

log = logging.getLogger(__name__)
_keep: list = []                      # the job handle must stay open for the life of the process


def install() -> bool:
    """Put this process in a kill-on-close job and watch its parent; True when both are in place."""
    if sys.platform != "win32" or _keep:
        return False
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, res in (("CreateJobObjectW", wintypes.HANDLE), ("OpenProcess", wintypes.HANDLE),
                      ("GetCurrentProcess", wintypes.HANDLE)):
        getattr(k32, name).restype = res
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    # Open the parent first: a handle cannot be fooled by the pid being reused after it ends.
    parent = k32.OpenProcess(0x00100000, False, os.getppid())      # SYNCHRONIZE
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000                                  # KILL_ON_JOB_CLOSE
    in_job = bool(job) and k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) \
        and k32.AssignProcessToJobObject(job, k32.GetCurrentProcess())
    if not in_job:
        log.warning("test run not in a kill-on-close job (error %s); children may outlive it",
                    ctypes.get_last_error())
    _keep.append(job)

    if parent:
        def watch():
            k32.WaitForSingleObject(parent, 0xFFFFFFFF)
            os._exit(1)

        threading.Thread(target=watch, name="exit-with-shell", daemon=True).start()
    return bool(in_job and parent)
