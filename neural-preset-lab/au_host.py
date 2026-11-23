"""Load the official AU and service its initialization events on the macOS main run loop."""
import ctypes
from pathlib import Path
from native_host import NativeHost
from threading import current_thread, main_thread

from pedalboard import load_plugin as pedalboard_load_plugin

INITIAL_SETTLE_SECONDS = 2.0


def service_events(seconds: float) -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("AU initialization requires the main thread")
    core = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    mode = ctypes.c_void_p.in_dll(core, "kCFRunLoopDefaultMode")
    run = core.CFRunLoopRunInMode
    run.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_bool]
    run.restype = ctypes.c_int32
    run(mode, seconds, False)


def load_plugin(path: str):
    if Path(path).stem == "Archetype Tim Henson X":
        return NativeHost(path)
    plugin = pedalboard_load_plugin(path)
    service_events(INITIAL_SETTLE_SECONDS)
    return plugin
