"""Pin and manage the continuous MiniFreak LaunchAgent."""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "runner"
SERVICE = RUNNER / "service"
MANIFEST = SERVICE / "deployment.json"
LAUNCH_PLIST = SERVICE / "launch.plist"
LABEL = "local.minifreak.continuous-blind.20261122t023035z"
DEPLOYMENT_ENV = "MINIFREAK_DEPLOYMENT_SHA256"
DOMAIN = f"gui/{os.getuid()}"
TARGET = f"{DOMAIN}/{LABEL}"
INSTALLED_PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
LOG_DIR = Path.home() / "Library/Logs/MiniFreak"
OUT_LOG = LOG_DIR / f"{LABEL}.out.log"
ERR_LOG = LOG_DIR / f"{LABEL}.err.log"
CAFFEINATE = Path("/usr/bin/caffeinate")
SANDBOX = Path("/usr/bin/sandbox-exec")
PYTHON = Path("/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python")
VENDOR = Path("/Library/Arturia/MiniFreak V")
VST = VENDOR / "MiniFreak V.vst3/Contents"
RESOURCES = VENDOR / "resources"
VOLUME = Path("/Volumes/external")
MIN_FREE_BYTES = 30 * 1024**3
COMMAND = [
    str(CAFFEINATE), "-i", str(PYTHON), "-I", "-B", "-u",
    str(RUNNER / "continuous.py"), "production",
]
REQUIRED_SOURCES = (
    "a/organizer.py", "b/collect.py", "runner/broker.py", "runner/continuous.py",
    "runner/service_admin.py", "shared/core.py", "shared/init.native",
)


def storage_free_bytes(root: Path) -> int | None:
    """Return free space on the mounted external drive."""
    try:
        if VOLUME.is_mount() and VOLUME.stat().st_dev == root.stat().st_dev:
            return shutil.disk_usage(root).free
    except OSError:
        return None
    return None


def storage_ok(root: Path) -> bool:
    free = storage_free_bytes(root)
    return free is not None and free >= MIN_FREE_BYTES


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def plist_bytes(digest: str | None = None) -> bytes:
    environment = {
        "LC_ALL": "C",
        "PATH": "/usr/bin:/bin",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    if digest is not None:
        environment[DEPLOYMENT_ENV] = digest
    return plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": COMMAND,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ThrottleInterval": 60,
        "ProcessType": "Standard",
        "WorkingDirectory": "/",
        "StandardOutPath": str(OUT_LOG),
        "StandardErrorPath": str(ERR_LOG),
        "EnvironmentVariables": environment,
    })


def source_hashes() -> dict[str, str]:
    sources = {ROOT / name for name in REQUIRED_SOURCES}
    for directory in ("a", "b", "runner", "shared"):
        sources.update((ROOT / directory).glob("*.py"))
    result = {}
    for path in sorted(sources):
        if path.is_symlink() or path.parent.resolve() != path.parent:
            raise RuntimeError(f"Deployment source is a symlink: {path}")
        result[str(path.relative_to(ROOT))] = file_digest(path)
    return result


def host_snapshot() -> dict[str, object]:
    if Path(sys.executable) != PYTHON:
        raise RuntimeError(f"Use the configured Python interpreter: {PYTHON}")
    files = {
        CAFFEINATE, SANDBOX, PYTHON.resolve(), PYTHON.parent.parent / "pyvenv.cfg",
        Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY"),
        VST / "MacOS/MiniFreak V", VST / "Info.plist",
        RESOURCES / "libminifreakvProcessor.dylib", RESOURCES / "minifreak_vst_params.xml",
        RESOURCES / "minifreak_internal_params.xml",
    }
    site = Path(sysconfig.get_path("platlib"))
    resolved_site = site.resolve()
    files.update(site.glob("*.pth"))
    packages = {}
    for name in ("numpy", "pedalboard"):
        package = distribution(name)
        if package.files is None:
            raise RuntimeError(f"Host package file list is unavailable: {name}")
        packages[name] = package.version
        for item in package.files:
            path = Path(str(package.locate_file(item))).resolve()
            if path.is_relative_to(resolved_site) and (
                path.suffix in {".py", ".so", ".dylib"} or path.name in {"METADATA", "RECORD"}
            ):
                files.add(path)
    return {
        "architecture": platform.machine(),
        "macos": platform.mac_ver()[0],
        "kernel_release": platform.release(),
        "python_executable": str(PYTHON),
        "python_resolved": str(PYTHON.resolve()),
        "python_version": sys.version,
        "packages": packages,
        "files": {str(path): file_digest(path) for path in sorted(files)},
    }


def manifest_bytes() -> bytes:
    return json_bytes({
        "version": 1,
        "service": LABEL,
        "root": str(ROOT),
        "min_free_bytes": MIN_FREE_BYTES,
        "launch_template_sha256": hashlib.sha256(plist_bytes()).hexdigest(),
        "sources": source_hashes(),
        "host": host_snapshot(),
    })


def ensure_regular(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise RuntimeError(f"Expected a regular file: {path}")


def write_new_file(path: Path, content: bytes, mode: int = 0o400) -> None:
    """Publish a file atomically without overwriting an existing path."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as handle:
        handle.write(content)
        handle.flush()
        os.fchmod(handle.fileno(), mode)
        os.fsync(handle.fileno())
        os.link(handle.name, path)


@contextmanager
def operation_lock() -> Iterator[None]:
    if SERVICE.is_symlink():
        raise RuntimeError(f"Service directory is a symlink: {SERVICE}")
    SERVICE.mkdir(mode=0o700, exist_ok=True)
    lock = os.open(SERVICE / "operations.lock", os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def expect_file(path: Path, expected: bytes) -> None:
    ensure_regular(path)
    if path.read_bytes() != expected:
        raise RuntimeError(f"Frozen deployment does not match: {path}")


def verified_deployment(require_installed: bool) -> tuple[str, bytes]:
    manifest = manifest_bytes()
    expect_file(MANIFEST, manifest)
    digest = hashlib.sha256(manifest).hexdigest()
    expected_plist = plist_bytes(digest)
    expect_file(LAUNCH_PLIST, expected_plist)
    if require_installed:
        expect_file(INSTALLED_PLIST, expected_plist)
    return digest, expected_plist


def verify_deployment(*, require_installed: bool = True) -> None:
    digest, _ = verified_deployment(require_installed)
    if require_installed and os.environ.get(DEPLOYMENT_ENV) != digest:
        raise RuntimeError("Production must use the frozen LaunchAgent environment")


def configure() -> None:
    with operation_lock():
        manifest = manifest_bytes()
        digest = hashlib.sha256(manifest).hexdigest()
        expected_plist = plist_bytes(digest)
        ensure_regular(MANIFEST)
        ensure_regular(LAUNCH_PLIST)
        if MANIFEST.exists():
            expect_file(MANIFEST, manifest)
        if LAUNCH_PLIST.exists():
            expect_file(LAUNCH_PLIST, expected_plist)
        if not MANIFEST.exists():
            write_new_file(MANIFEST, manifest)
        if not LAUNCH_PLIST.exists():
            write_new_file(LAUNCH_PLIST, expected_plist)
    print(digest)


def launchctl(*args: str) -> str:
    result = subprocess.run(
        ["/bin/launchctl", *args], check=False, capture_output=True, text=True, timeout=20,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"launchctl {' '.join(args)} failed: {message}")
    return result.stdout


def loaded_job() -> str | None:
    result = subprocess.run(
        ["/bin/launchctl", "print", TARGET], check=False, capture_output=True,
        text=True, timeout=20,
    )
    if result.returncode == 0:
        return result.stdout
    if result.returncode == 113 and f'Could not find service "{LABEL}"' in result.stderr:
        return None
    raise RuntimeError(f"Could not inspect LaunchAgent: {result.stderr.strip()}")


def check_loaded_job(job: str, digest: str) -> None:
    lines = [line.strip() for line in job.splitlines()]
    args_start = lines.index("arguments = {") + 1 if "arguments = {" in lines else 0
    if (
        f"path = {INSTALLED_PLIST}" not in lines
        or lines[args_start:args_start + len(COMMAND) + 1] != [*COMMAND, "}"]
        or f"{DEPLOYMENT_ENV} => {digest}" not in lines
        or f"stdout path = {OUT_LOG}" not in lines
        or f"stderr path = {ERR_LOG}" not in lines
    ):
        raise RuntimeError("Loaded LaunchAgent configuration does not match the frozen deployment")


def install() -> None:
    with operation_lock():
        digest, expected = verified_deployment(require_installed=False)
        job = loaded_job()
        ensure_regular(INSTALLED_PLIST)
        if job is not None:
            check_loaded_job(job, digest)
            expect_file(INSTALLED_PLIST, expected)
        elif INSTALLED_PLIST.exists():
            expect_file(INSTALLED_PLIST, expected)
        if LOG_DIR.is_symlink():
            raise RuntimeError(f"Log directory is a symlink: {LOG_DIR}")
        LOG_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_regular(OUT_LOG)
        ensure_regular(ERR_LOG)
        if not INSTALLED_PLIST.exists():
            INSTALLED_PLIST.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_new_file(INSTALLED_PLIST, expected)
        expect_file(INSTALLED_PLIST, expected)
        launchctl("enable", TARGET)
        if job is None:
            launchctl("bootstrap", DOMAIN, str(INSTALLED_PLIST))
        elif "state = not running" in (line.strip() for line in job.splitlines()):
            launchctl("kickstart", TARGET)
        active = loaded_job()
        if active is None:
            raise RuntimeError("The LaunchAgent did not register")
        check_loaded_job(active, digest)
    print(TARGET)


def stop() -> None:
    with operation_lock():
        job = loaded_job()
        if job is None and not INSTALLED_PLIST.exists():
            return
        if job is not None and f"path = {INSTALLED_PLIST}" not in (
            line.strip() for line in job.splitlines()
        ):
            raise RuntimeError("The loaded LaunchAgent uses a different plist")
        launchctl("disable", TARGET)
        if job is not None:
            launchctl("bootout", TARGET)


def status() -> None:
    job = loaded_job()
    if job is None:
        print(f"{TARGET} is not loaded")
    else:
        print(job, end="")
    print(json_bytes({
        "external_free_bytes": storage_free_bytes(ROOT),
        "min_free_bytes": MIN_FREE_BYTES,
        "manifest": str(MANIFEST),
        "installed_plist": str(INSTALLED_PLIST),
        "production_status": str(RUNNER / "status.json"),
        "pilot_status": str(RUNNER / "pilot-status.json"),
        "bank_status": str(RUNNER / "bank-status.json"),
    }).decode(), end="")


def main() -> int:
    actions = ("plan", "configure", "verify", "install", "status", "stop")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    action = parser.parse_args().action
    os.umask(0o077)
    try:
        if action == "plan":
            sys.stdout.buffer.write(plist_bytes())
        elif action == "configure":
            configure()
        elif action == "verify":
            digest, _ = verified_deployment(require_installed=INSTALLED_PLIST.exists())
            print(digest)
        elif action == "install":
            install()
        elif action == "status":
            status()
        elif action == "stop":
            stop()
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
