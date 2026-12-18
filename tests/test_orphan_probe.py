"""#2290 (D2011): a test run dies with the shell that started it. The first test is the long-lived
run the second one starts and kills; it does nothing in a normal run."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_PROBE = "NAGA_ORPHAN_PROBE"
_PARENT = '''
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-n", "2", "-p", "no:timeout",
                          "tests/test_orphan_probe.py::test_probe_sleeps"])
time.sleep(300)
'''


@pytest.mark.skipif(_PROBE not in os.environ, reason="started by test_run_dies_with_its_shell")
def test_probe_sleeps():
    Path(os.environ[_PROBE]).write_text(f"{os.getpid()} {os.getppid()}")
    time.sleep(300)


def _alive(pid: int) -> bool:
    import ctypes
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = ctypes.c_void_p
    handle = k32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))
    k32.CloseHandle(ctypes.c_void_p(handle))
    return code.value == 259


@pytest.mark.skipif(sys.platform != "win32", reason="Windows does not end children with their parent; others do")
@pytest.mark.slow
def test_run_dies_with_its_shell(tmp_path):
    root = Path(__file__).resolve().parents[1]
    pidfile = tmp_path / "pids.txt"
    env = {**os.environ, _PROBE: str(pidfile), "PYTHONPATH": str(root)}
    parent = subprocess.Popen([sys.executable, "-c", _PARENT], cwd=root, env=env)
    pids: list[int] = []
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not pidfile.exists():
            time.sleep(0.3)
        assert pidfile.exists(), "the probe never started"
        worker, master = (int(x) for x in pidfile.read_text().split())
        pids = [worker, master]
        parent.kill()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(_alive(p) for p in pids):
            time.sleep(0.2)
        assert not any(_alive(p) for p in pids)
    finally:
        parent.kill()
        for pid in pids:
            if _alive(pid):                           # own probe processes only, by pid
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
