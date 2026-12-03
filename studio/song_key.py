"""Emit the Studio spectral key candidate independently of separation and tempo."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from acoustic.transcription_media import decode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    try:
        estimator = importlib.import_module("acoustic.key_estimation")
        if estimator.__file__ is None:
            raise ValueError("Key estimator has no source file")
        model = Path(estimator.__file__).with_name("key_model.py")
        with model.open("rb") as stream:
            model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        with args.audio.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        result = estimator.estimate_key(decode(args.audio))
        print(
            json.dumps(
                {
                    "key_candidate": result,
                    "source_path": str(args.audio.resolve()),
                    "source_sha256": source_hash,
                    "model_sha256": model_hash,
                    "human_listening": "not_verified",
                },
                allow_nan=False,
            )
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
