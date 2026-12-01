"""Build filesystem allowlists for the worker and restricted VST render service."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path("/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python")
RUNTIME = PYTHON.resolve().parent.parent
SITE = PYTHON.parent.parent / "lib/python3.12/site-packages"
VENDOR = Path("/Library/Arturia")
VST_PARENT = VENDOR / "MiniFreak V"
RESOURCES = VST_PARENT / "resources"
SYSTEM_DATA = Path("/System/Volumes/Data")


def clauses(mode, access, kind, paths):
    return f"({mode} {access} " + " ".join(
        f"({kind} {json.dumps(str(path))})" for path in paths
    ) + ")\n"


def read_scope(subpaths, files=()):
    return clauses("allow", "file-read*", "subpath", subpaths) + (
        clauses("allow", "file-read*", "literal", files) if files else ""
    )


def paths_with_aliases(paths):
    return [alias for path in paths for alias in (path, SYSTEM_DATA / str(path).lstrip("/"))]


RUNTIME_DIRS = [
    RUNTIME, "/System/Library", "/usr/lib", "/private/var/db/timezone",
    SITE / "numpy", SITE / "pedalboard", SITE / "pedalboard_native",
]
RUNTIME_FILES = [
    PYTHON, PYTHON.parent.parent / "pyvenv.cfg", SITE / "pedalboard_native.cpython-312-darwin.so",
    SITE, "/", "/dev/null", "/dev/urandom", "/dev/random", "/private/etc/localtime", "/private/etc/hosts",
]
BASE = "(version 1)\n(allow default)\n(deny network*)\n"
WORKER_BASE = BASE + "(deny file-read*)\n(deny file-write*)\n(deny mach-lookup)\n"
STARTUP_DENIES = [
    ROOT / "a", ROOT / "b", ROOT / "pilot-01", ROOT / "pilot-02", ROOT / "production",
    ROOT.parent / "pretender-20261121T030559Z", ROOT.parent / "dry-osc1-blind-20261120",
    VST_PARENT / "tmp", RESOURCES / "HardwarePresets", RESOURCES / "tmp",
    RESOURCES / "temp", VENDOR / "Backup",
]


def worker_policy(public, work, bank=()):
    reads = read_scope([*RUNTIME_DIRS, ROOT / "shared", ROOT / "b", public, work], [*RUNTIME_FILES, *bank])
    writes = clauses("allow", "file-write*", "subpath", [work])
    traverse = clauses("allow", "file-read-metadata", "literal",
                       [*work.parents, *public.parents, *(parent for path in bank for parent in path.parents)])
    return WORKER_BASE + reads + traverse + writes


def broker_policy(public, target_wav=False):
    denied = [
        *[path for path in STARTUP_DENIES if path not in (
            VST_PARENT / "tmp", RESOURCES / "HardwarePresets",
        )],
        ROOT.parent, VENDOR / "Presets/MiniFreak V/Tutorials", VENDOR / "Presets/FactoryEdit",
    ]
    restricted_data = (
        '(deny file-read-data (regex #"/Arturia/Presets/MiniFreak V/[^/]+/[^/]+/[^/]+$"))\n'
        '(deny file-read-data (regex #"/HardwarePresets/.*[.]mnfx$"))\n'
        '(deny file-read-data (regex #"/MiniFreak V/tmp/lastpresetc[.]pref$"))\n'
    )
    read_needed = [ROOT / "shared", ROOT / "runner"]
    allowed = [public / "public.mid"]
    if target_wav:
        allowed.append(public / "reference.wav")
    return BASE + clauses(
        "deny", "file-read*", "subpath", paths_with_aliases(denied)
    ) + read_scope(read_needed, allowed) + restricted_data + clauses(
        "deny", "file-write*", "subpath", paths_with_aliases([VENDOR, ROOT])
    )
