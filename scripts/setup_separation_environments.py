from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"msst": "3.12.15"}


def install(name: str) -> dict:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required")
    output = ROOT / "runs/mvsep-model-setup"
    output.mkdir(parents=True, exist_ok=True)
    env = ROOT / "environments" / name
    python = env / "bin/python"
    commands = []
    if not python.exists():
        commands.append([uv, "venv", "--python", PROFILES[name], str(env)])
    commands.append(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "-r",
            str(ROOT / "config/separation-environments" / f"{name}.txt"),
        ]
    )
    result: dict[str, Any] = {"environment": name, "python": str(python), "status": "installing"}
    with (output / f"{name}.install.log").open("w") as log:
        for command in commands:
            log.write(json.dumps(command) + "\n")
            log.flush()
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=log, check=False)
            if process.returncode:
                result.update(status="failed", returncode=process.returncode)
                break
        else:
            result["status"] = "installed"
            freeze = subprocess.run(
                [uv, "pip", "freeze", "--python", str(python)],
                capture_output=True,
                text=True,
                check=True,
            )
            (output / f"{name}.lock.txt").write_text(freeze.stdout)
    result["updated_at"] = datetime.now(UTC).isoformat()
    (output / f"{name}.install.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="*", choices=list(PROFILES))
    args = parser.parse_args()
    names = args.profiles or list(PROFILES)
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(install, names))
    if any(result["status"] != "installed" for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
