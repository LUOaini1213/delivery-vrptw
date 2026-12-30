"""What else the machine is doing while something is timed; peak memory; staying on one logical processor.

Windows and Linux, standard library only.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

WINDOWS = sys.platform == "win32"


def _busy_seconds():
    """Processor seconds used by everything since the start, summed over all logical processors."""
    if WINDOWS:
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
        return (kernel.value + user.value - idle.value) / 1e7       # "kernel" contains the idle time
    with open("/proc/stat", encoding="ascii") as fh:
        v = [int(x) for x in fh.readline().split()[1:9]]
    return (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")


class OtherLoad:
    """with OtherLoad() as load: ...; then load.share is the part of all processors that other programs used."""

    def __enter__(self):
        self.wall, self.own, self.busy = time.perf_counter(), time.process_time(), _busy_seconds()
        return self

    def __exit__(self, *_):
        wall, own = time.perf_counter() - self.wall, time.process_time() - self.own
        self.share = max(0.0, _busy_seconds() - self.busy - own) / (max(wall, 1e-9) * os.cpu_count())


def peak_memory_mb():
    """Largest amount of physical memory this process has held so far, in MiB."""
    if WINDOWS:
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t),
                        *((f"field{k}", ctypes.c_size_t) for k in range(7))]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(kernel.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return c.peak / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def stay_on_one_processor(which=2):
    if WINDOWS:
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        if not kernel.SetProcessAffinityMask(wintypes.HANDLE(kernel.GetCurrentProcess()), ctypes.c_size_t(1 << which)):
            raise OSError("could not pin the process")
    else:
        os.sched_setaffinity(0, {which % os.cpu_count()})
