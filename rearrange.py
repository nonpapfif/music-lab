"""Arrange a source passage for a lineup and export a rehearsal package."""

import argparse
import json
from pathlib import Path

from engine import arrange, midi, parts, render_arrangement, score_xml

__all__ = ["arrange", "main", "midi", "parts", "score_xml"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        source, profile = (json.loads(p.read_text()) for p in (args.source, args.profile))
        render_arrangement(source, profile, args.output)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
