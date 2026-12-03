"""Render additional family outputs on the exact frozen mixture with installed Mega-53.

Run only inside the coordinator's exclusive separation window.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from acoustic.file_identity import file_sha256
from stem_separation.registry import DEFAULT_REGISTRY, read_models
from stem_separation.runtime import assets_root, module_command
from stem_separation.separation_model_worker import model_sha256

TARGETS = ("strings", "bowed_strings", "brass", "woodwind", "wind", "back-vocal")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--limit-seconds", type=int, default=3300)
    args = parser.parse_args()
    model = next(m for m in read_models(DEFAULT_REGISTRY) if m["id"] == "mvsep-mega-53")
    digest = model_sha256(model)
    python = assets_root() / "environments/msst/bin/python"
    rows = json.loads(args.manifest.read_text())["tracks"]
    start = time.monotonic()
    for row in rows:
        if args.split not in ("both", row["split"]):
            continue
        output = args.output / "extra" / row["track"]
        source = Path(row["mixture"])
        if file_sha256(source) != row["mixture_sha256"]:
            raise ValueError(f"Input changed: {source}")
        identity = {
            "input": str(source),
            "output": str(output),
            "model": model,
            "targets": list(TARGETS),
            "selected_outputs": list(TARGETS),
            "strict_targets": True,
            "input_sha256": row["mixture_sha256"],
            "model_sha256": digest,
        }
        job = output / "job.json"
        receipt = output / "raw-manifest.json"
        if receipt.exists() and all((output / f"{target}.wav").is_file() for target in TARGETS):
            if json.loads(job.read_text()) != identity:
                raise ValueError(f"Saved job identity changed: {job}")
            continue
        if time.monotonic() - start > args.limit_seconds:
            print("Exclusive window is nearly over; resume the remaining tracks later.", flush=True)
            break
        output.mkdir(parents=True, exist_ok=True)
        if job.exists() and json.loads(job.read_text()) != identity:
            raise ValueError(f"Saved job identity changed: {job}")
        job.write_text(json.dumps(identity, indent=2))
        with (output / "command.log").open("a") as log:
            subprocess.run(
                [
                    *module_command(python, "separation_model_worker", unbuffered=True),
                    "--job",
                    str(job),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
        print(row["track"], flush=True)


if __name__ == "__main__":
    main()
