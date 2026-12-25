"""Ask Windows not to slow down a long run.

Windows 11 may treat a program without its own window as background work and run it
on the slow, power-saving CPU cores. Training then crawls, although the GPU has
nothing to do: the CPU cannot hand it work fast enough. On an i7-13700H with an
RTX 4050, one 30 s training clip took about 1010 ms this way and 133 ms without it.
"""

from __future__ import annotations

import sys


def use_full_speed() -> bool:
    """Switch power saving off for this process only. True if Windows accepted it.

    Changes no system setting and ends with the process. Does nothing on Linux/Mac.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    # control = 1: we decide about execution speed; state = 0: and we want no slowing down.
    wish = PowerThrottling(1, 1, 0)
    power_throttling = 4  # ProcessPowerThrottling
    return bool(kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), power_throttling,
                                               ctypes.byref(wish), ctypes.sizeof(wish)))
