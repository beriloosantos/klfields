"""Memory and disk checks before large allocations or writes.

The checks never stop a run: when the estimate exceeds what is available they emit a
:class:`ResourceWarning`-like :class:`KLFieldsResourceWarning` (a ``UserWarning``, so it
is shown by default) and the computation continues. To stop instead, turn the warning
into an error::

    import warnings, klfields as kf
    warnings.simplefilter("error", kf.KLFieldsResourceWarning)

or pass ``check_memory=False`` to skip the check. :func:`estimate_memory` gives the same
numbers beforehand, to plan a run (e.g. the number of samples per batch).
"""

from __future__ import annotations

import os
import shutil
import sys
import warnings

__all__ = ["KLFieldsResourceWarning", "available_memory", "free_disk", "estimate_memory", "check_memory",
           "check_disk"]

#: fraction of the available memory/disk above which a warning is emitted
SAFETY = 0.8


class KLFieldsResourceWarning(UserWarning):
    """An allocation or a file is predicted to exceed the available memory or disk space."""


def available_memory() -> int | None:
    """Bytes of memory available to new allocations, or None when unknown."""
    try:  # most accurate when installed
        import psutil

        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    if sys.platform == "win32":
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullAvailPhys)
        return None
    try:  # macOS and other POSIX systems: total physical memory as an upper bound
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def free_disk(path=".") -> int | None:
    """Free bytes on the file system that holds ``path`` (or its parent folder)."""
    p = os.path.abspath(os.fspath(path))
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return int(shutil.disk_usage(p).free)
    except OSError:
        return None


def _fmt(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024 or unit == "TB":
            return f"{nbytes:.1f} {unit}" if unit != "B" else f"{int(nbytes)} B"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def estimate_memory(n_samples: int, n_values: int, n_modes: int, n_components: int = 1) -> dict:
    """Bytes needed to sample ``n_samples`` fields with ``n_values`` values each.

    Counts the output array, the germs and one temporary of the output size (the
    mean is added to the fluctuation). Returns ``{"required", "available", "fits"}``;
    ``available`` is None when the system does not report it.
    """
    out = 8 * n_samples * n_values * n_components
    need = 2 * out + 8 * n_samples * n_modes
    avail = available_memory()
    return {"required": int(need), "available": avail, "fits": avail is None or need <= SAFETY * avail}


def check_memory(nbytes: int, what: str, stacklevel: int = 3) -> bool:
    """Warn (do not raise) when ``nbytes`` exceeds the safe share of the available memory."""
    avail = available_memory()
    if avail is None or nbytes <= SAFETY * avail:
        return True
    warnings.warn(f"{what} needs about {_fmt(nbytes)} but only {_fmt(avail)} of memory is available; the run "
                  "continues and may swap or fail. Reduce the size (e.g. sample in batches) or stop it with "
                  "warnings.simplefilter('error', klfields.KLFieldsResourceWarning).",
                  KLFieldsResourceWarning, stacklevel=stacklevel)
    return False


def check_disk(nbytes: int, path, what: str, stacklevel: int = 3) -> bool:
    """Warn (do not raise) when ``nbytes`` exceeds the safe share of the free disk space at ``path``."""
    free = free_disk(path)
    if free is None or nbytes <= SAFETY * free:
        return True
    warnings.warn(f"{what} may need up to {_fmt(nbytes)} (before compression) but only {_fmt(free)} is free at "
                  f"{os.path.dirname(os.path.abspath(os.fspath(path)))}; the write continues and may fail.",
                  KLFieldsResourceWarning, stacklevel=stacklevel)
    return False
