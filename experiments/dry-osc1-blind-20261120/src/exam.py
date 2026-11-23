"""Generate one private MiniFreak V target and its anonymous audio reference."""

import argparse
import os
import secrets
import sys
from pathlib import Path

from dry_host import (
    ENGINES,
    KNOB_BOUNDS,
    DryHost,
    sha256,
    write_bytes,
    write_json,
    write_wav,
)

TRUTH_SCHEMA = "dry-osc1-blind-exam/v1"
REFERENCE_FILE = "reference.wav"
PRESET_FILE = "reference.vstpreset"
TRUTH_FILE = "truth.json"


def run(freeze: Path, public_dir: Path, private_dir: Path) -> None:
    if not freeze.is_file() or not freeze.stat().st_size:
        raise ValueError("Expected a nonempty freeze file")
    freeze_hash = sha256(freeze)
    public_dir = public_dir.resolve()
    private_dir = private_dir.resolve()
    if (
        public_dir == private_dir
        or public_dir in private_dir.parents
        or private_dir in public_dir.parents
    ):
        raise ValueError("Public and private directories must be separate")
    if any(path.exists() for path in (public_dir, private_dir)):
        raise FileExistsError("Exam output directories must be new")

    host = DryHost()
    configuration = host.configuration()
    private_dir.mkdir(mode=0o700)

    rng = secrets.SystemRandom()
    engine = rng.choice(ENGINES)
    low, high = KNOB_BOUNDS
    knobs = tuple(low + (high - low) * rng.random() for _ in range(3))
    preset = host.preset_bytes(engine, knobs)
    audio, readback = host.render_fresh(engine, knobs, preset)
    if sha256(freeze) != freeze_hash:
        raise RuntimeError("Freeze file changed while rendering the exam")

    target_file = private_dir / PRESET_FILE
    write_bytes(target_file, preset)
    target_file.chmod(0o600)
    public_dir.mkdir()
    reference_file = public_dir / REFERENCE_FILE
    write_wav(reference_file, audio)
    write_json(
        private_dir / TRUTH_FILE,
        {
            "schema": TRUTH_SCHEMA,
            "freeze_sha256": freeze_hash,
            "reference_sha256": sha256(reference_file),
            "preset_sha256": sha256(target_file),
            "engine": engine,
            "knobs": list(knobs),
            "knob_labels": list(host.labels[engine]),
            "vst_state_readback": readback,
            "render_configuration": configuration,
            "draw": {
                "engine": "uniform choice from the 23 published OSC1 engine labels",
                "knobs": "three independent uniform draws over the published normalized range",
                "generator": "secrets.SystemRandom",
                "draws": 1,
            },
        },
    )
    (private_dir / TRUTH_FILE).chmod(0o600)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--public-dir", type=Path, required=True)
    parser.add_argument("--private-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        run(args.freeze, args.public_dir, args.private_dir)
    # An instrument exception could include settings from the private patch.
    except Exception:  # noqa: BLE001
        print("Exam generation failed; no redraw performed.", file=sys.stderr)
        return 1
    print("Anonymous reference generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
