"""Arrange a source passage for a lineup and export a rehearsal package."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from audit_log import AuditLog
from engine import arrange, midi, parts, render_arrangement, score_xml

__all__ = ["arrange", "main", "midi", "parts", "score_xml"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "profile", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    phase = "read_source"
    try:
        source = json.loads(args.source.read_text())
        phase = "read_profile"
        profile = json.loads(args.profile.read_text())
        phase = "render_arrangement"
        render_arrangement(source, profile, args.output)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        if phase == "render_arrangement" and isinstance(exc, (ValueError, TypeError)):
            phase = "validate_arrangement"
        audit = AuditLog(args.output.parent)
        job = uuid4().hex
        try:
            audit.path.parent.mkdir(parents=True, exist_ok=True)
            audit.record(job, phase, "failed", error=exc)
        except OSError as audit_error:
            parser.error(f"{exc} (also unable to write the audit: {audit_error})")
        parser.error(f"{exc} (audit job {job} in {audit.path})")


if __name__ == "__main__":
    main()
