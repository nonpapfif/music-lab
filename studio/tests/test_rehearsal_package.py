from pathlib import Path

import pytest

from research.rehearsal_package import inspect_run
from research.song_agent_legacy_bundle import digest, write


def fixture_run(root: Path, dependencies: list[str]) -> Path:
    source = root / "source.flac"
    source.write_bytes(b"source")
    write(root / "run.json", {"audio": {"path": str(source), "sha256": digest(source)}})
    attempt = root / "recording" / "attempt"
    attempt.mkdir(parents=True)
    artifact = attempt / "manifest.json"
    artifact.write_text("{}")
    evidence = attempt / "evidence.json"
    write(
        evidence,
        {
            "id": "recording/attempt",
            "step": "recording",
            "source_path": str(source),
            "source_sha256": digest(source),
            "dependencies": dependencies,
            "artifacts": [{"path": str(artifact), "sha256": digest(artifact)}],
        },
    )
    evidence.with_suffix(".sha256").write_text(digest(evidence) + "\n")
    draft = root / "drafts" / "attempt"
    draft.mkdir(parents=True)
    write(draft / "evidence-index.json", {"recording": str(evidence)})
    return artifact


def test_verified_package_rejects_changed_producer_artifact(tmp_path: Path) -> None:
    artifact = fixture_run(tmp_path, [])
    _, records, _ = inspect_run(tmp_path)
    assert records["recording"]["id"] == "recording/attempt"
    artifact.write_text("changed")
    with pytest.raises(ValueError, match="Artifact changed"):
        inspect_run(tmp_path)


def test_verified_package_rejects_inconsistent_dependencies(tmp_path: Path) -> None:
    fixture_run(tmp_path, ["separation/missing"])
    with pytest.raises(ValueError, match="inconsistent dependencies"):
        inspect_run(tmp_path)
