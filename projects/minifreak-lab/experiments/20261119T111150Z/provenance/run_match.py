"""Run the installed matcher with outbound IP traffic blocked and record the command."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = Path("/Users/elsholtzia/Music/tone/minifreak")


def main():
    label = sys.argv[1]
    destination = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "match")
    cmd = ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network-outbound (remote ip))",
           str(REPO / ".venv/bin/python"), "-m", "minifreak_lab.matcher",
           str(ROOT / "input/reference.wav"), str(ROOT / "input/phrase.mid"), str(destination),
           "--cache", str(ROOT / (sys.argv[3] if len(sys.argv)>3 else "cache")), "--factory-list", str(ROOT / "input/factory.json"),
           "--tail-seconds", "1.5", "--max-trials", "24"]
    env_dir = ROOT / "provenance"
    record = env_dir / f"{label}.json"
    if record.exists():
        raise FileExistsError(record)
    start = time.perf_counter()
    with (env_dir / f"{label}.log").open("x") as log:
        run = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=False)
    report = {"command": cmd, "cwd": str(REPO), "exit_code": run.returncode,
              "wall_seconds": time.perf_counter()-start,
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((REPO / "minifreak_lab").glob("*.py"))}}
    manifest = destination / "manifest.json"
    if run.returncode == 0 and manifest.is_file():
        (env_dir / f"{label}-manifest.json").write_bytes(manifest.read_bytes())
    record.write_text(json.dumps(report,indent=2)+"\n")
    print(label, report["exit_code"], round(report["wall_seconds"], 2))
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
