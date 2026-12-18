"""Run the Music Lab recording-to-band evidence workflow without sharing Python runtimes."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from accuracy.core import moved

ROOT = Path(__file__).resolve().parents[1]
STUDIO = ROOT / "studio"
TONE = ROOT / "tone"
DEFAULT_MODEL = "bs-roformer-sw-fixed-installed"
LIVE_MODEL = "live-video-ensemble"
DEFAULT_TARGETS = ["vocals", "guitar", "bass", "drums", "piano", "other"]
LIVE_TARGETS = ["vocals", "guitar", "bass", "drums", "piano", "synth"]
Record = dict[str, Any]
SYNTH_LABELS = {"synth", "synthesizer", "synthesiser", "synth lead", "synth pad"}
GUITAR_LABELS = {
    "guitar",
    "guitars",
    "electric guitar",
    "acoustic guitar",
    "lead guitar",
    "rhythm guitar",
}


def stem_label(name: str) -> str:
    return re.sub(r" \d+$", "", " ".join(re.split(r"[-_\s]+", name.lower())).strip())


def probe_files(library: Path) -> list[Record]:
    rows = json.loads(library.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Guitar probe library must be a nonempty list")
    return [
        file_record(library.parent / Path(row["path"]).expanduser()) for row in rows
    ]


class Unavailable(RuntimeError):
    """A missing capability or dependency, not a negative musical finding."""


class ToolFailure(RuntimeError):
    def __init__(self, exit_code: int, stderr: Path):
        super().__init__(f"Tool exited {exit_code}; see {stderr}")
        self.exit_code = exit_code
        self.stderr = stderr


def digest(path: Path) -> str:
    with moved(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> Record:
    data = json.loads(moved(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected an object: {path}")
    return data


def publish(path: Path, contents: str) -> None:
    """Publish a complete immutable file, never replacing prior evidence."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as stream:
        temporary = Path(stream.name)
        stream.write(contents)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def save(path: Path, data: Any) -> None:
    publish(
        path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def stamp() -> str:
    return datetime.now(UTC).isoformat()


def file_record(path: Path) -> Record:
    return {"path": str(moved(path).resolve(strict=True)), "sha256": digest(path)}


def section_model_hash(sections: list[Record]) -> str | None:
    hashes = set()
    for section in sections:
        evidence = section.get("evidence")
        value = (
            evidence.get("functional_model_sha256")
            if isinstance(evidence, dict)
            else None
        )
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            return None
        hashes.add(value)
    return next(iter(hashes)) if len(hashes) == 1 else None


def verify_files(files: list[Record]) -> None:
    for item in files:
        if digest(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"Saved evidence changed: {item['path']}")


def save_evidence(path: Path, record: Record) -> None:
    """Pin the projected receipt independently of the producer-file digests."""
    payload = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    # Publish the receipt last, so an interrupted write is never a reusable attempt.
    publish(path.with_suffix(".sha256"), fingerprint + "\n")
    publish(path, payload)


def load_evidence(path: Path, config: Record) -> Record:
    """Refuse changed or pre-integrity receipts instead of trusting their projections."""
    fingerprint = path.with_suffix(".sha256")
    if not fingerprint.is_file():
        raise ValueError(f"Unverified evidence receipt (missing SHA-256): {path}")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != fingerprint.read_text().strip():
        raise ValueError(f"Saved evidence receipt changed: {path}")
    record = json.loads(payload)
    if (
        not isinstance(record, dict)
        or record.get("id") != f"{path.parent.parent.name}/{path.parent.name}"
        or record.get("step") != path.parent.parent.name
        or record.get("source_path") != config["audio"]["path"]
        or record.get("source_sha256") != config["audio"]["sha256"]
    ):
        raise ValueError(f"Evidence receipt identity mismatch: {path}")
    verify_files(record["artifacts"])
    if (
        record["step"] == "key"
        and record["status"] == "complete"
        and (
            len(record["artifacts"]) != 1
            or record["data"] != read(Path(record["artifacts"][0]["path"]))
        )
    ):
        raise ValueError(f"Key receipt disagrees with verified producer output: {path}")
    if record["step"] == "guitar_tone" and record["status"] in ("complete", "partial"):
        artifacts = {item["path"] for item in record["artifacts"]}
        for part in record["data"]["parts"]:
            if part["status"] != "candidate":
                continue
            report = Path(part["report_path"]).resolve()
            if str(report) not in artifacts or part["report"] != read(report):
                raise ValueError(
                    f"Guitar tone receipt disagrees with verified renderer: {path}"
                )
    return record


def validate_slug(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", value):
        raise argparse.ArgumentTypeError("Use a lowercase artist-song or version slug")
    return value


@contextlib.contextmanager
def model_lock(directory: Path | None) -> Iterator[None]:
    if directory is None:
        yield
        return
    if (directory / "sep.reserved").exists():
        raise Unavailable("Heavy-model time reserved; resume later")
    lock = directory / "sep.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise Unavailable("Heavy-model lock occupied; resume later") from error
    try:
        (lock / "owner").write_text(f"{ROOT.name} PID {os.getpid()} {stamp()}\n")
        if (directory / "sep.reserved").exists():
            raise Unavailable("Heavy-model time reserved; resume later")
        yield
    finally:
        (lock / "owner").unlink(missing_ok=True)
        lock.rmdir()


@contextlib.contextmanager
def run_lock(root: Path) -> Iterator[None]:
    with (root / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another process owns this run") from error
        yield


class Pipeline:
    def __init__(self, output: Path, config: Record, lock: Path | None):
        self.output = output
        self.config = config
        self.lock = lock
        self.results: dict[str, Record] = {}
        self.commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        self.env = {**os.environ, "MCOPY_ASSETS_ROOT": config["assets"]}
        self.env.pop("PYTHONPATH", None)
        self.env.pop("PYTHONHOME", None)
        self.commands: list[Record] = []

    def command(
        self, attempt: Path, component: str, args: list[str], *, heavy: bool = False
    ) -> Path:
        cwd = STUDIO if component == "studio" else TONE
        executable = self.config[f"{component}_python"]
        if not Path(executable).is_file():
            raise Unavailable(f"{component} interpreter not installed: {executable}")
        argv = [executable, *args]
        component_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True
        ).strip()
        index = len(self.commands) + 1
        stdout = attempt / f"{index:03d}.stdout"
        stderr = attempt / f"{index:03d}.stderr"
        with (
            model_lock(self.lock if heavy else None),
            stdout.open("x") as out,
            stderr.open("x") as err,
        ):
            completed = subprocess.run(
                argv,
                cwd=cwd,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                check=False,
            )
        self.commands.append(
            {
                "argv": argv,
                "cwd": str(cwd),
                "git_commit": component_commit,
                "exit_code": completed.returncode,
                "stdout": str(stdout),
                "stderr": str(stderr),
            }
        )
        if completed.returncode:
            raise ToolFailure(completed.returncode, stderr)
        return stdout

    def data(self, name: str) -> Record:
        return self.results[name]["data"]

    def duration(self) -> float:
        return float(self.data("recording")["audio"]["duration_seconds"])

    def source_interval(self) -> Record:
        recording = self.results.get("recording", {}).get("data", {})
        source = recording.get("source", {})
        return {
            "coordinate_system": "original-input-seconds",
            "start": source.get("trim_offset_seconds", self.config["start"] or 0),
            "end": source.get("trim_end_seconds", self.config["end"]),
        }

    def stage(
        self,
        name: str,
        dependencies: tuple[str, ...],
        tool: str,
        limits: list[str],
        action: Callable[[Path], tuple[Record, list[Path], Any]],
    ) -> None:
        directory = self.output / name
        directory.mkdir(exist_ok=True)
        deps = [self.results[d]["id"] for d in dependencies]
        for path in sorted(directory.glob("*/evidence.json"), reverse=True):
            previous = load_evidence(path, self.config)
            if previous["status"] == "complete" and previous["dependencies"] == deps:
                self.results[name] = previous
                return
        attempt = directory / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        attempt.mkdir()
        self.commands = []
        record = {
            "schema_version": 1,
            "id": f"{name}/{attempt.name}",
            "step": name,
            "dependencies": deps,
            "source_path": self.config["audio"]["path"],
            "source_sha256": self.config["audio"]["sha256"],
            "source_time_range": self.source_interval(),
            "tool": tool,
            "git_commit": self.commit,
            "orchestrator_sha256": digest(Path(__file__)),
            "created_at": stamp(),
            "analyst": "Music Lab tools",
            "reviewer": "pending",
            "human_listening": "not_verified",
            "confidence": None,
            "limits": limits,
            "model_hash": None,
            "status": "unconfirmed",
            "data": {},
            "artifacts": [],
        }
        try:
            if missing := [
                d for d in dependencies if self.results[d]["status"] != "complete"
            ]:
                raise Unavailable(
                    f"Required evidence unavailable: {', '.join(missing)}"
                )
            data, files, model_hash = action(attempt)
            # Reject non-finite or unserializable output at the producing step.
            json.dumps(data, allow_nan=False)
            record.update(
                data=data,
                artifacts=[file_record(p) for p in files],
                model_hash=model_hash,
                status="complete",
            )
            if name == "arrangement" and not data["non_band_coverage_available"]:
                record.update(
                    status="partial",
                    reason="Non-band coverage unavailable on this checkout",
                )
            if name == "synth_tone" and data.get("status") != "complete":
                record.update(
                    status="partial", reason="Tone matcher did not complete validation"
                )
            if name in ("guitar_fx", "vocal_fx") and any(
                window.get("retryable") for window in data["windows"]
            ):
                record.update(
                    status="partial", reason="FX window failed; resume to retry"
                )
            if name == "guitar_tone" and any(
                part["status"] != "candidate" for part in data["parts"]
            ):
                record.update(
                    status="partial",
                    reason="Guitar tone part unavailable; resume to retry",
                )
        except Unavailable as exc:
            record["reason"] = str(exc)
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            subprocess.SubprocessError,
        ) as exc:
            record.update(status="failed", reason=str(exc))
        record["commands"] = self.commands
        if name == "recording" and record["status"] == "complete":
            source = record["data"]["source"]
            record["source_time_range"] = {
                "coordinate_system": "original-input-seconds",
                "start": source["trim_offset_seconds"],
                "end": source["trim_end_seconds"],
            }
        if name == "synth_tone" and record["status"] in ("complete", "partial"):
            offset = float(self.data("recording")["source"]["trim_offset_seconds"])
            interval = record["data"]["excerpt"]
            record["source_time_range"].update(
                start=offset + interval["start"], end=offset + interval["end"]
            )
        save_evidence(attempt / "evidence.json", record)
        self.results[name] = record
        print(f"{name}: {record['status']}", flush=True)

    def recording(self, work: Path) -> tuple[Record, list[Path], Any]:
        configured = self.config.get("recording_bundle")
        if configured:
            verify_files([configured])
            manifest = Path(configured["path"])
        else:
            folder = work / "bundle"
            args = [
                "-m",
                "recording_timeline",
                str(folder),
                "--title",
                self.config["title"],
                "--input",
                self.config["audio"]["path"],
                "--version",
                self.config["version"],
                "--steps-per-beat",
                "4",
            ]
            if self.config.get("kind") == "live":
                args += ["--live-grid", "auto"]
            for key in ("start", "end", "source_url", "bpm"):
                if self.config[key] is not None:
                    args += ["--" + key.replace("_", "-"), str(self.config[key])]
            self.command(work, "studio", args)
            manifest = folder / "manifest.json"
        result = read(
            self.command(
                work,
                "studio",
                ["-m", "stem_analysis", "inspect-timeline", str(manifest)],
            )
        )
        if configured:
            verify_files([configured])
        if result["recording_id"] != self.config["audio"]["sha256"]:
            raise ValueError("Recording bundle does not identify the input audio")
        if result["source"]["version"] != self.config["version"]:
            raise ValueError(
                "Recording bundle version does not match the selected version"
            )
        if (
            self.config["source_url"]
            and result["source"]["url"] != self.config["source_url"]
        ):
            raise ValueError("Recording bundle URL does not match the selected source")
        result["manifest_path"] = str(manifest)
        result["reused_bundle"] = bool(configured)
        return result, [manifest, Path(result["audio_path"])], None

    def sections(self, work: Path) -> tuple[Record, list[Path], Any]:
        timeline = self.data("recording")["timeline"]
        return (
            {
                "sections": timeline["sections"],
                "basis": timeline["section_basis"],
                **(
                    {"key_sections": timeline["key_sections"]}
                    if "key_sections" in timeline
                    else {}
                ),
                "source_timeline_commit": self.results["recording"]["git_commit"],
            },
            [],
            section_model_hash(timeline["sections"]),
        )

    def key(self, work: Path) -> tuple[Record, list[Path], Any]:
        if not (STUDIO / "acoustic/key_estimation.py").is_file():
            raise Unavailable("Spectral key estimator not available on this checkout")
        audio = self.data("recording")["audio_path"]
        report = self.command(work, "studio", ["-m", "song_key", audio])
        result = read(report)
        if (
            "key_candidate" not in result
            or (
                result["key_candidate"] is not None
                and (
                    not isinstance(result["key_candidate"], str)
                    or not re.fullmatch(
                        r"[A-G](?:#|b)? (?:major|minor)", result["key_candidate"]
                    )
                )
            )
            or result.get("source_path") != str(Path(audio).resolve())
            or result.get("source_sha256") != self.data("recording")["audio"]["sha256"]
            or not isinstance(result.get("model_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", result["model_sha256"])
            or result.get("human_listening") != "not_verified"
        ):
            raise ValueError("Malformed key report or incorrect source identity")
        return result, [report], result["model_sha256"]

    def separation(self, work: Path) -> tuple[Record, list[Path], Any]:
        recording = self.data("recording")["manifest_path"]
        model = self.config["separation_model"]
        configured = self.config.get("stem_bundle")
        if configured:
            verify_files([configured])
            manifest = Path(configured["path"])
        else:
            folder = work / "bundle"
            self.command(
                work,
                "studio",
                [
                    "-m",
                    "stem_analysis",
                    "separate",
                    recording,
                    str(folder),
                    "--model",
                    model,
                    "--targets",
                    *self.config["targets"],
                ],
                heavy=True,
            )
            manifest = folder / "manifest.json"
        result = read(
            self.command(
                work,
                "studio",
                [
                    "-m",
                    "audio_transcription",
                    "inspect-stems",
                    str(manifest),
                    "--recording",
                    recording,
                ],
            )
        )
        if configured:
            verify_files([configured])
        result["manifest_path"] = str(manifest)
        result["reused_bundle"] = bool(configured)
        layer_path = manifest.parent / result["layer_map"]["path"]
        result["layer_evidence"] = read(layer_path)
        files = [manifest, layer_path, *map(Path, result["stem_paths"].values())]
        return result, files, result["model"].get("sha256")

    def transcribe(self, work: Path, method: str) -> tuple[Record, list[Path], Any]:
        stems = self.data("separation")
        selected = list(stems["stems"])
        if method == "basic-pitch":
            selected = [
                s
                for s in selected
                if stem_label(s)
                not in (
                    "drums",
                    "drum",
                    "drum kit",
                    "percussion",
                    "kick",
                    "snare",
                    "hh",
                    "toms",
                )
            ]
        if not selected:
            raise Unavailable("No appropriate stem candidates")
        folder = work / "candidates"
        args = [
            "-m",
            "audio_transcription",
            "transcribe",
            stems["manifest_path"],
            "--recording",
            self.data("recording")["manifest_path"],
            "--method",
            method,
            "--output",
            str(folder),
        ]
        for stem in selected:
            args += ["--stem", stem]
        if method == "basic-pitch":
            if not self.config.get("checkpoint"):
                raise Unavailable("Basic Pitch checkpoint not installed")
            verify_files([self.config["checkpoint"]])
            args += ["--checkpoint", self.config["checkpoint"]["path"]]
            args += self.synth_pitch_args(selected)
        self.command(work, "studio", args)
        result = read(folder / "manifest.json")
        if method == "basic-pitch":
            verify_files([self.config["checkpoint"]])
            if (
                result["transcription"]["checkpoint_sha256"]
                != self.config["checkpoint"]["sha256"]
            ):
                raise ValueError(
                    "Transcription checkpoint does not match the frozen model"
                )
        result["manifest_path"] = str(folder / "manifest.json")
        if method == "basic-pitch" and self.config.get("synth_pitch"):
            result["requested_synth_pitch"] = self.config["synth_pitch"]
        for layer in result["layers"]:
            layer["notes"]["absolute_path"] = str(folder / layer["notes"]["path"])
            layer["notes"]["data"] = read(folder / layer["notes"]["path"])["notes"]
            layer["midi"]["absolute_path"] = str(folder / layer["midi"]["path"])
        return (
            result,
            list(folder.iterdir()),
            result["transcription"]["checkpoint_sha256"],
        )

    def synth_pitch_args(self, stems: list[str]) -> list[str]:
        selection = self.config.get("synth_pitch")
        if selection and any(stem_label(stem) in SYNTH_LABELS for stem in stems):
            return [f"--synth-pitch-{selection}"]
        return []

    def guitar_tone(self, work: Path) -> tuple[Record, list[Path], Any]:
        separation = self.data("separation")
        guitars = [
            name
            for name in separation["stem_paths"]
            if stem_label(name) in GUITAR_LABELS
        ]
        if not guitars:
            raise Unavailable("No separated guitar part")
        library = self.config.get("guitar_probe_library")
        if not library:
            raise Unavailable(
                "Guitar tone matching requires an explicit independent DI probe library"
            )
        probes = self.config["guitar_probe_files"]
        calibration = self.config.get("guitar_calibration")
        inputs = [library, *probes, *([calibration] if calibration else [])]
        verify_files(inputs)
        length = min(4.0, self.duration())
        if length < 1:
            raise Unavailable("Guitar tone matching requires at least one second")
        layers = {
            row["layer_id"]: row for row in separation["layer_evidence"]["layers"]
        }
        parts = []
        files = [Path(item["path"]) for item in inputs]
        renderer_hashes = set()
        for index, stem in enumerate(guitars):
            regions = layers.get(stem, {}).get("regions", [])
            levels = [
                row
                for row in regions
                if isinstance(row.get("rms_dbfs"), (int, float))
                and "start_seconds" in row
                and "end_seconds" in row
            ]
            starts = [i * length for i in range(math.floor(self.duration() / length))]
            start = max(
                starts,
                key=lambda s: sum(
                    max(
                        0.0,
                        min(s + length, row["end_seconds"])
                        - max(s, row["start_seconds"]),
                    )
                    * 10 ** (row["rms_dbfs"] / 10)
                    for row in levels
                ),
            )
            path = separation["stem_paths"][stem]
            target = work / f"part-{index:03d}"
            args = [
                "-m",
                "guitar_tone_match",
                path,
                str(target),
                "--probe-library",
                library["path"],
                "--start",
                str(start),
                "--duration",
                str(length),
            ]
            if calibration:
                args += ["--model", calibration["path"]]
            part = {
                "stem": stem,
                "start": start,
                "duration": length,
                "selection": "highest measured layer energy window"
                if levels
                else "first window; layer activity unconfirmed",
            }
            try:
                self.command(work, "tone", args)
                report_path = target / "match.json"
                report = read(report_path)
                if (
                    report["source_sha256"] != separation["stems"][stem]["sha256"]
                    or report["di_sha256"] not in {item["sha256"] for item in probes}
                    or report["start_s"] != start
                    or not 1 <= report["duration_s"] <= length + 0.001
                    or not isinstance(report["qc"], dict)
                    or report["model_sha256"]
                    != (calibration["sha256"] if calibration else None)
                    or report["status"] != "pending_user_listening"
                    or not {
                        "probe_mode",
                        "probe_independence",
                        "di",
                        "initial_loss",
                        "matched_reload_loss",
                        "renderer_binary_sha256",
                    }
                    <= report.keys()
                ):
                    raise ValueError(
                        "Guitar tone report disagrees with reference, probe or model"
                    )
                renderer_hashes.add(report["renderer_binary_sha256"])
                files.extend(p for p in target.rglob("*") if p.is_file())
                parts.append(
                    part
                    | {
                        "status": "candidate",
                        "report": report,
                        "report_path": str(report_path),
                    }
                )
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
                parts.append(part | {"status": "unconfirmed", "reason": str(exc)})
        verify_files(inputs)
        return (
            {"parts": parts},
            files,
            next(iter(renderer_hashes)) if len(renderer_hashes) == 1 else None,
        )

    def harmony(self, work: Path) -> tuple[Record, list[Path], Any]:
        source = Path(self.data("dsp")["manifest_path"]).parent / "source.json"
        result = read(source)
        return (
            {
                "key_candidate": result.get("key_candidate"),
                "global_key_status": (
                    "candidate" if result.get("key_candidate") else "unconfirmed"
                ),
                "local_key_candidates": result.get("local_key_candidates", []),
                "chord_candidates": result.get("chord_candidates", []),
                "ensemble_chord_candidates": result.get(
                    "ensemble_chord_candidates", []
                ),
                "source_path": str(source),
                "source_dsp_commit": self.results["dsp"]["git_commit"],
            },
            [source],
            None,
        )

    def refined_sections(self, work: Path) -> tuple[Record, list[Path], Any]:
        recording = self.data("recording")
        timeline = recording["timeline"]
        source = recording["source"]
        dsp_source = Path(self.data("dsp")["manifest_path"]).parent / "source.json"
        adoption = work / "adoption.json"
        save(
            adoption,
            {
                "sha256": recording["audio"]["sha256"],
                "gain_db": source["gain_db"],
                "original_sha256": recording["recording_id"]
                if source["identity_basis"] == "original-sha256"
                else None,
                "source_start_seconds": source["trim_offset_seconds"],
                "source_end_seconds": source["trim_end_seconds"],
                "source_id": source.get("source_id"),
                "url": source.get("url"),
                "boundary_verified": source.get("boundary_verified", False),
            },
        )
        folder = work / "section-bundle"
        args = [
            "-m",
            "recording_timeline",
            str(folder),
            "--title",
            recording["title"],
            "--input",
            recording["audio_path"],
            "--prepared-source",
            str(adoption),
            "--version",
            self.config["version"],
            "--section-evidence",
            str(dsp_source),
            "--meter",
            str(timeline["beats_per_bar"]),
            "--steps-per-beat",
            str(timeline["steps_per_beat"]),
        ]
        if timeline.get("tempo_source") in ("beat-this", "live-onset"):
            method = "beat-this" if timeline["tempo_source"] == "beat-this" else "onset"
            args += ["--live-grid", method]
        if timeline.get("tempo_source") == "user":
            args += ["--bpm", str(timeline["tempo"])]
        if timeline["first_downbeat"]["method"] == "user":
            args += ["--first-downbeat", str(timeline["first_downbeat"]["seconds"])]
        mapped_inputs = []
        if timeline.get("meter_map"):
            meter_map = work / "meter-map.json"
            save(meter_map, timeline["meter_map"])
            args += ["--meter-map", str(meter_map)]
            mapped_inputs.append(meter_map)
        self.command(work, "studio", args)
        manifest = folder / "manifest.json"
        result = read(
            self.command(
                work,
                "studio",
                ["-m", "stem_analysis", "inspect-timeline", str(manifest)],
            )
        )
        if (
            result["recording_id"] != recording["recording_id"]
            or result["audio"]["sha256"] != recording["audio"]["sha256"]
            or result["timeline"]["bars"] != timeline["bars"]
        ):
            raise ValueError("Refined section evidence changed source or bar clock")
        return (
            {
                "sections": result["timeline"]["sections"],
                "basis": result["timeline"]["section_basis"],
                **(
                    {"key_sections": result["timeline"]["key_sections"]}
                    if "key_sections" in result["timeline"]
                    else {}
                ),
                "prior_timeline_revision": recording["timeline_revision"],
                "alternate_section_revision": result["timeline_revision"],
                "section_evidence_sha256": result["timeline"][
                    "section_evidence_sha256"
                ],
            },
            [adoption, manifest, Path(result["audio_path"]), dsp_source, *mapped_inputs],
            section_model_hash(result["timeline"]["sections"]),
        )

    def fx(self, work: Path, kind: str) -> tuple[Record, list[Path], Any]:
        if not (TONE / f"{kind}_fx.py").is_file():
            raise Unavailable(f"{kind.title()} FX not available on this checkout")
        data = self.data("separation")
        stem = "guitar" if kind == "guitar" else "vocals"
        if stem not in data["stem_paths"]:
            raise Unavailable(f"No separated {stem} stem")
        path = data["stem_paths"][stem]
        calibration = (
            self.config.get("vocal_tune_calibration") if kind == "vocal" else None
        ) or self.config[f"{kind}_calibration"]
        if calibration:
            verify_files([calibration])
        # Keep the estimator's native window size and explicit tail coverage.
        window = 12.0 if kind == "guitar" else 30.0
        if kind == "guitar" and calibration:
            window = float(
                read(Path(calibration["path"])).get("window_seconds", window)
            )
        if not math.isfinite(window) or window <= 0 or (
            kind == "guitar" and not 1 <= window <= 60
        ):
            raise ValueError(f"Invalid window_seconds: {window}")
        windows = []
        files: list[Path] = []
        duration = self.duration()
        for index in range(math.ceil(duration / window)):
            start = index * window
            length = min(window, duration - start)
            if length < 1.0:
                windows.append(
                    {
                        "start": start,
                        "duration": length,
                        "status": "unconfirmed",
                        "reason": "Tail shorter than one analysis second",
                        "retryable": False,
                    }
                )
                continue
            args = ["-m", f"{kind}_fx", path]
            if kind == "vocal":
                target = work / f"window-{index:04d}.json"
                args.append(str(target))
            args += ["--start", str(start), "--duration", str(length)]
            if calibration:
                option = "--model" if kind == "guitar" else "--calibration"
                args += [option, calibration["path"]]
            # An estimated tempo/key is not a known tempo/key. Do not supply either.
            if self.config["bpm"] is not None:
                args += ["--bpm", str(self.config["bpm"])]
            try:
                log = self.command(work, "tone", args)
            except RuntimeError as exc:
                # Only the producer's exact quiet-signal abstention is terminal.
                # Other errors, including a missing runtime, remain retryable.
                quiet = (
                    kind == "guitar"
                    and isinstance(exc, ToolFailure)
                    and exc.exit_code == 1
                    and exc.stderr.read_text(errors="replace")
                    .rstrip()
                    .splitlines()[-1:]
                    == ["ValueError: Signal too quiet to analyze"]
                )
                if quiet and isinstance(exc, ToolFailure):
                    files.append(exc.stderr)
                    reason = f"Signal too quiet to analyze; see {exc.stderr}"
                else:
                    reason = str(exc)
                windows.append(
                    {
                        "start": start,
                        "duration": length,
                        "status": "unconfirmed",
                        "reason": reason,
                        "retryable": not quiet,
                    }
                )
                continue
            report = log if kind == "guitar" else target
            measured = read(report)
            actual_start = (
                measured["start_s"] if kind == "guitar" else measured["start"]
            )
            actual_duration = (
                measured["duration_s"] if kind == "guitar" else measured["duration"]
            )
            if not (
                math.isfinite(actual_start)
                and math.isfinite(actual_duration)
                and abs(actual_start - start) < 0.001
                and 0 < actual_duration <= length + 0.001
            ):
                raise ValueError("FX report does not match its reference window")
            files.append(report)
            windows.append(
                {
                    "start": actual_start,
                    "duration": actual_duration,
                    "requested_start": start,
                    "requested_duration": length,
                    "status": "candidate",
                    "report": measured,
                    "report_path": str(report),
                }
            )
        if not windows or (kind == "vocal" and not files):
            raise Unavailable(
                "No window yielded a usable estimate; inspect command logs"
            )
        if calibration:
            verify_files([calibration])
        return (
            {
                "stem": stem,
                "stem_path": path,
                "windows": windows,
                "coordinate_system": "prepared-audio-seconds",
            },
            files,
            calibration["sha256"] if calibration else None,
        )

    def synth(self, work: Path) -> tuple[Record, list[Path], Any]:
        matcher = TONE / "minifreak_lab/matcher.py"
        if (
            not (TONE / "minifreak_lab/match_search_features.py").is_file()
            or not matcher.is_file()
            or "--factory-ranking" not in matcher.read_text()
        ):
            raise Unavailable(
                "Synth tone ranking interface not available on this checkout"
            )
        synth_stems = [
            name
            for name in self.data("separation")["stem_paths"]
            if stem_label(name) in SYNTH_LABELS
        ]
        if not synth_stems:
            raise Unavailable(
                "No isolated synth stem; a piano or other stem is not a synth"
            )
        layer = next(
            (
                layer
                for layer in self.data("notes")["layers"]
                if layer["layer_id"] in synth_stems and layer["note_count"]
            ),
            None,
        )
        if not layer or not layer["note_count"]:
            raise Unavailable("No synth performance MIDI candidates")
        stem = self.data("separation")["stem_paths"][layer["layer_id"]]
        length = min(12, int(self.duration()))
        if length < 1:
            raise Unavailable("No complete second for an aligned synth audition")
        notes = layer["notes"]["data"]
        trailing = 0.1
        # Select the fixed window with the greatest total candidate note duration.
        starts = range(0, int(self.duration()) - length + 1, length)
        start = max(
            starts,
            key=lambda s: sum(
                n["end_seconds"] - n["start_seconds"]
                for n in notes
                if s <= n["start_seconds"] < n["end_seconds"] <= s + length - trailing
            ),
        )
        inputs = work / "aligned"
        receipt = self.command(
            work,
            "studio",
            [
                "-m",
                "song_synth_reference",
                stem,
                layer["notes"]["absolute_path"],
                str(inputs),
                "--start",
                str(start),
                "--length",
                str(length),
                "--trailing-seconds",
                str(trailing),
            ],
        )
        reference = inputs / "reference.wav"
        midi = inputs / "performance.mid"
        folder = work / "match"
        args = [
            "-m",
            "minifreak_lab.matcher",
            str(reference),
            str(midi),
            str(folder),
            "--cache",
            str(work / "cache"),
        ]
        if self.config["synth_factory_list"]:
            verify_files([self.config["synth_factory_list"]])
            args += ["--factory-list", self.config["synth_factory_list"]["path"]]
        manifest = folder / "manifest.json"
        try:
            self.command(work, "tone", args)
        except RuntimeError:
            if not manifest.is_file():
                raise
        result = read(manifest)
        if self.config["synth_factory_list"]:
            verify_files([self.config["synth_factory_list"]])
        result["excerpt"] = read(receipt) | {
            "selection": "greatest summed fully contained candidate note duration"
        }
        result["stem"] = layer["layer_id"]
        # The plugin's binary identity and each preset hash remain in the manifest.
        identity = result.get("plugin_identity")
        fields = identity.split("|") if isinstance(identity, str) else []
        plugin_hash = (
            fields[-2]
            if len(fields) > 1 and re.fullmatch(r"[a-f0-9]{64}", fields[-2])
            else None
        )
        return (
            result,
            [receipt, reference, midi, *[p for p in folder.rglob("*") if p.is_file()]],
            plugin_hash,
        )

    def arrangement(self, work: Path) -> tuple[Record, list[Path], Any]:
        # Use the real model-assisted Studio arrangement path with supplied aligned
        # stems. The separate DSP evidence remains an independent chord/grid candidate.
        recording = self.data("recording")
        separation = self.data("separation")
        folder = work / "library"
        args = [
            "-m",
            "studio",
            "run",
            recording["manifest_path"],
            str(folder),
            "--backend",
            "auto",
            "--profile",
            "band-live",
        ]
        args += ["--stem-bundle", separation["manifest_path"]]
        pitch_args = self.synth_pitch_args(list(separation["stem_paths"]))
        args += pitch_args
        recognized_synth = any(
            stem_label(name) in SYNTH_LABELS for name in separation["stem_paths"]
        )
        synth_checkpoint = self.config.get("tsumugi_synth_checkpoint")
        automatic_synth = recognized_synth and not pitch_args and bool(synth_checkpoint)
        if recognized_synth and not pitch_args and not synth_checkpoint:
            # Preserve the frozen model choice of older runs or absent checkpoints.
            args.append("--no-tsumugi-synth")
        if automatic_synth:
            verify_files([synth_checkpoint])
        if not self.config.get("checkpoint"):
            raise Unavailable(
                "Basic Pitch checkpoint not installed for model-assisted arrangement"
            )
        verify_files([self.config["checkpoint"]])
        receipt = self.command(work, "studio", args, heavy=automatic_synth)
        verify_files([self.config["checkpoint"]])
        if automatic_synth:
            verify_files([synth_checkpoint])
        session = read(receipt)
        source = Path(session["source"])
        variant = Path(session["arrangement"])
        analysis = read(source)
        for field, expected in {
            "recording_id": recording["recording_id"],
            "timeline_revision": recording["timeline_revision"],
            "mix_sha256": recording["audio"]["sha256"],
        }.items():
            if analysis.get(field) != expected:
                raise ValueError(f"Studio arrangement source lost {field}")
        review_path = variant / "review.json"
        result = read(review_path)
        note_model_status = analysis.get("note_model_status")
        synth_models = {}
        for track in analysis.get("tracks", []):
            name = track["name"]
            if (
                stem_label(name) in SYNTH_LABELS
                and track.get("transcription_backend") == "tsumugi_and_spectrum"
            ):
                worker = (source.parent / track["path"]).resolve().parent / f"{name}-tsumugi.json"
                synth_models[name] = read(worker)["identity"]["model_sha256"]
                if not synth_checkpoint or synth_models[name] != synth_checkpoint["sha256"]:
                    raise ValueError("Arrangement Tsumugi checkpoint does not match the frozen model")
        return (
            {
                "allocation": result["allocation"],
                "decisions": result["decisions"],
                "practice_tracks": result["practice_tracks"],
                "review_path": str(review_path),
                "analysis_source_path": str(source),
                "requested_backend": analysis.get("requested_backend"),
                "note_model_status": note_model_status,
                "arrangement_key_candidate": analysis.get("key_candidate"),
                "arrangement_chord_candidates": analysis.get(
                    "ensemble_chord_candidates", []
                ),
                "synth_pitch_ranker": analysis.get("synth_pitch_ranker", False),
                "synth_pitch_combined": analysis.get("synth_pitch_combined", False),
                "requested_synth_pitch": self.config.get("synth_pitch"),
                **({"tsumugi_synth_models": synth_models} if synth_models else {}),
                **(
                    {"synth_transcription_status": analysis["synth_transcription_status"]}
                    if "synth_transcription_status" in analysis
                    else {}
                ),
                "separated_guitar_decoder_parts": [
                    track["name"]
                    for track in analysis.get("tracks", [])
                    if track.get("guitar_from_mix") is True
                ],
                "guitar_technique_candidates": [
                    {
                        "instrument": phrase["instrument"],
                        "bar": phrase["bar"],
                        "marks": phrase["guitar_technique_evidence"],
                    }
                    for phrase in analysis.get("phrases", [])
                    if phrase.get("guitar_technique_evidence")
                ],
                "non_band_coverage_available": bool(
                    result["allocation"].get("non_band_coverage")
                ),
            },
            [receipt, *[p for p in folder.rglob("*") if p.is_file()]],
            self.config["checkpoint"]["sha256"]
            if note_model_status == "ready"
            else next(iter(synth_models.values()), None),
        )

    def run(self) -> dict[str, Record]:
        self.stage(
            "recording",
            (),
            "stem_analysis inspect-timeline; prior recording bundle evidence review"
            if self.config.get("recording_bundle")
            else "recording_timeline; stem_analysis inspect-timeline",
            ["Source identity is verified; musical grid and meter remain candidates."],
            self.recording,
        )
        self.stage(
            "sections",
            ("recording",),
            "recording_timeline section estimates",
            [
                "Boundaries follow the proposed bar grid.",
                "Repeated passages and functional role candidates require listening review.",
            ],
            self.sections,
        )
        self.stage(
            "key",
            ("recording",),
            "song_key spectral key estimator",
            ["Candidate major/minor key; null denotes abstention, not no key."],
            self.key,
        )
        self.stage(
            "separation",
            ("recording",),
            "audio_transcription inspect-stems; prior stem bundle evidence review"
            if self.config.get("stem_bundle")
            else "stem_analysis separate; inspect-stems",
            [
                "Model output labels do not establish audible instrument presence.",
                "Bleed, mix residual and unselected layers require review.",
            ],
            self.separation,
        )
        self.stage(
            "notes",
            ("recording", "separation"),
            "audio_transcription basic-pitch",
            ["Raw note candidates; no pitch/onset/release or fingering review."],
            lambda work: self.transcribe(work, "basic-pitch"),
        )
        self.stage(
            "dsp",
            ("recording", "separation"),
            "audio_transcription dsp",
            [
                (
                    "Independent quantized source candidates for chord and section evidence, "
                    "not raw model pitches or the separate model-assisted arrangement analysis."
                )
            ],
            lambda work: self.transcribe(work, "dsp"),
        )
        self.stage(
            "harmony",
            ("dsp",),
            "Studio DSP source.json harmony evidence review",
            [
                "Global key may be unconfirmed; chord and local key estimates need review."
            ],
            self.harmony,
        )
        self.stage(
            "refined_sections",
            ("recording", "dsp"),
            "recording_timeline --section-evidence",
            [
                "Alternative section-candidate revision with measured phrase evidence.",
                "Original prepared audio, bar grid and stem identities are unchanged.",
                "No human annotation of semantic section labels.",
            ],
            self.refined_sections,
        )
        self.stage(
            "guitar_fx",
            ("separation",),
            "guitar_fx",
            [
                "Blind QC candidates, not identified original gear or confirmed controls."
            ],
            lambda work: self.fx(work, "guitar"),
        )
        if self.config.get("guitar_tone_enabled", True) and self.config.get(
            "guitar_probe_library"
        ):
            self.stage(
                "guitar_tone",
                ("recording", "separation"),
                "guitar_tone_match",
                [
                    "One representative audition per named guitar stem; no inferred lead/rhythm split.",
                    "Library DI independence and QC acoustic/dial equivalence remain unverified.",
                    "No original device identity or hardware control.",
                ],
                self.guitar_tone,
            )
        self.stage(
            "vocal_fx",
            ("separation",),
            "vocal_fx",
            [
                "Mantra audition candidates; overlap, room and separation bleed mimic FX."
            ],
            lambda work: self.fx(work, "vocal"),
        )
        self.stage(
            "synth_tone",
            ("separation", "notes"),
            "minifreak_lab.matcher",
            [
                "Candidate rendered against estimated performance MIDI; patch not identified.",
                "One representative window only; other synth passages remain unconfirmed.",
                "Boundary-crossing candidates are excluded, not assigned invented note releases.",
                "Candidate MIDI uses a fixed audition velocity, not measured original velocities.",
                "Human listening and hardware reproduction pending.",
            ],
            self.synth,
        )
        self.stage(
            "arrangement",
            ("recording", "separation"),
            "studio run --backend auto --profile band-live",
            [
                (
                    "Studio uses model-assisted grid transcription when available, with supplied "
                    "aligned stem inputs; the raw note and DSP evidence remain independent."
                ),
                "Unseparated sounds remain unresolved.",
                "Modeled playability and sound fit require band rehearsal.",
            ],
            self.arrangement,
        )
        return self.results


def claims(results: dict[str, Record]) -> dict[str, Record]:
    """Build exact machine-authored claims. The LLM may order, but never alter, these."""
    output = {}
    for name, record in results.items():
        identifier = record["id"]
        data = record["data"]
        if record["status"] not in ("complete", "partial"):
            summary: Any = {"unconfirmed": record.get("reason", record["status"])}
        elif name == "recording":
            timeline = data["timeline"]
            tempo_source = timeline.get("tempo_source")
            summary = {
                "source": data["source"],
                "recording_id": data["recording_id"],
                "audio": data["audio"],
                "tempo_candidate": (
                    timeline["tempo"]
                    if tempo_source in ("user", "onset", "live-onset", "beat-this")
                    else None
                ),
                "tempo_source": tempo_source,
                "grid_tempo": timeline["tempo"],
            }
        elif name in ("sections", "refined_sections"):
            summary = data
        elif name == "separation":
            summary = {
                "model": data["model"],
                "stem_candidates": list(data["stems"]),
                "layer_evidence": data["layer_map"],
                "manifest": data["manifest_path"],
                "reused_bundle": data["reused_bundle"],
                "layer_presence": {
                    item["layer_id"]: item.get("presence")
                    for item in data["layer_evidence"]["layers"]
                },
            }
        elif name in ("notes", "dsp"):
            summary = {
                "manifest": data["manifest_path"],
                **(
                    {
                        "requested_synth_pitch": data["requested_synth_pitch"],
                        "transcription": data["transcription"],
                    }
                    if "requested_synth_pitch" in data
                    else {}
                ),
                "layers": [
                    {
                        k: v
                        for k, v in layer.items()
                        if k in ("layer_id", "note_count", "note_kind")
                    }
                    | {
                        "notes": layer["notes"]["absolute_path"],
                        "midi": layer["midi"]["absolute_path"],
                    }
                    | (
                        {"guitar_from_mix": True}
                        if layer.get("guitar_from_mix") is True
                        else {}
                    )
                    for layer in data["layers"]
                ],
            }
        elif name in ("guitar_fx", "vocal_fx"):
            summary = {
                "stem": data["stem"],
                "windows": [
                    {key: window[key] for key in ("start", "duration", "status")}
                    | (
                        {"unconfirmed": window["reason"]}
                        if "reason" in window
                        else {
                            key: window["report"].get(key)
                            for key in (
                                ("estimates", "quad_cortex")
                                if name == "guitar_fx"
                                else (
                                    "presence",
                                    "mantra_fields",
                                    "parameter_methods",
                                    "limitations",
                                )
                            )
                        }
                        | (
                            {"schema": 4}
                            if name == "vocal_fx"
                            and window["report"].get("schema") == 4
                            else {}
                        )
                    )
                    for window in data["windows"]
                ],
            }
        elif name == "guitar_tone":
            summary = {
                "parts": [
                    {
                        key: part[key]
                        for key in ("stem", "start", "duration", "selection", "status")
                    }
                    | (
                        {"unconfirmed": part["reason"]}
                        if "reason" in part
                        else {
                            key: part["report"][key]
                            for key in (
                                "qc",
                                "probe_mode",
                                "probe_independence",
                                "di",
                                "di_sha256",
                                "initial_loss",
                                "matched_reload_loss",
                                "duration_s",
                                "renderer_binary_sha256",
                            )
                        }
                        | {"report_path": part["report_path"]}
                    )
                    for part in data["parts"]
                ],
            }
        elif name == "synth_tone":
            summary = {
                "status": data.get("status"),
                "selected_source": data.get("selected_source"),
                "plugin_identity": data.get("plugin_identity"),
                "excerpt": data["excerpt"],
                "comparison": data.get("comparison"),
                **({"stem": data["stem"]} if "stem" in data else {}),
            }
        elif name == "arrangement":
            summary = {
                k: data.get(k)
                for k in (
                    "allocation",
                    "review_path",
                    "analysis_source_path",
                    "requested_backend",
                    "note_model_status",
                    "arrangement_key_candidate",
                )
            }
            summary.update(
                {
                    key: data[key]
                    for key in (
                        "synth_pitch_ranker",
                        "synth_pitch_combined",
                        "requested_synth_pitch",
                        "tsumugi_synth_models",
                        "synth_transcription_status",
                        "separated_guitar_decoder_parts",
                        "guitar_technique_candidates",
                    )
                    if key in data
                }
            )
            summary["non_band_coverage"] = (
                "candidate" if data["non_band_coverage_available"] else "unconfirmed"
            )
            # A decision count is not a claim that every audible original layer was separated.
            coverage: Record = {}
            for row in data["decisions"]:
                source = row["source_instrument"]
                entry = coverage.setdefault(
                    source, {"decisions": {}, "assignments": []}
                )
                status = row["status"]
                entry["decisions"][status] = entry["decisions"].get(status, 0) + 1
                if row.get("player"):
                    assignment = {
                        "player": row["player"],
                        "instrument": row["instrument"],
                    }
                    if assignment not in entry["assignments"]:
                        entry["assignments"].append(assignment)
            summary["source_decisions"] = coverage
        else:
            summary = data
        output[identifier] = {
            "heading": name.replace("_", " ").title(),
            "values": summary,
            "limits": record["limits"],
            "provenance": {
                k: record[k]
                for k in (
                    "tool",
                    "git_commit",
                    "model_hash",
                    "source_path",
                    "source_time_range",
                    "analyst",
                    "confidence",
                    "reviewer",
                    "human_listening",
                    "status",
                )
            },
        }
    return output


def validate_order(selection: Record, evidence: Record) -> list[str]:
    order = selection.get("evidence_order")
    if (
        set(selection) != {"evidence_order"}
        or not isinstance(order, list)
        or (not all(isinstance(i, str) for i in order))
        or len(order) != len(evidence)
        or set(order) != set(evidence)
    ):
        raise ValueError(
            "Synthesis must return every evidence ID once and no other values"
        )
    return order


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def claim_lines(step: str, data: Record) -> list[str]:
    """Render user-facing findings without giving an LLM a free-text fact field."""
    if "unconfirmed" in data:
        return [f"- Unconfirmed: {data['unconfirmed']}"]
    if step == "recording":
        if data["tempo_candidate"] is not None:
            tempo_line = (
                f"- Tempo candidate (not confirmed): {data['tempo_candidate']} BPM "
                f"(source: {data['tempo_source']})."
            )
        elif data["tempo_source"] == "fallback":
            tempo_line = f"- Musical tempo: unconfirmed; fallback grid only: {data['grid_tempo']} BPM."
        else:
            tempo_line = (
                f"- Musical tempo: unconfirmed; grid only: {data['grid_tempo']} BPM "
                "(unknown provenance)."
            )
        return [
            f"- Recording identity: `{data['recording_id']}`.",
            f"- Prepared audio duration: {data['audio']['duration_seconds']:.3f} seconds.",
            tempo_line,
            f"- Source provenance: {compact(data['source'])}",
        ]
    if step in ("sections", "refined_sections"):
        lines = [f"- Boundary method: {data['basis']}."]
        for section in data["sections"]:
            evidence = section.get("evidence")
            group = evidence.get("repeat_group") if isinstance(evidence, dict) else None
            repeat = (
                f", repeat group {group}" if type(group) is int and group > 0 else ""
            )
            lines.append(
                f"- {section['name']}: bars {section['start_bar']}–{section['end_bar']}, "
                f"{section['start']:.3f}–{section['end']:.3f} s (prepared clock{repeat})."
            )
        if data.get("key_sections"):
            lines.append(f"- Local-key grid ranges: `{compact(data['key_sections'])}`.")
        return lines
    if step == "key":
        return [f"- Global key candidate: {data['key_candidate'] or 'unconfirmed'}."]
    if step == "separation":
        return [
            f"- Model: {data['model']['id']}; reused bundle: {data['reused_bundle']}.",
            *[
                f"- {name}: {data['layer_presence'].get(name) or 'unconfirmed'}."
                for name in data["stem_candidates"]
            ],
            f"- Aligned bundle: `{data['manifest']}`.",
        ]
    if step in ("notes", "dsp"):
        lines = []
        if data.get("requested_synth_pitch"):
            option = data["requested_synth_pitch"]
            applied = data["transcription"].get(f"synth_pitch_{option}") is True
            lines.append(
                f"- Synth pitch opt-in {option}: {'applied' if applied else 'unconfirmed (no recognized synth stem)'}."
            )
        for layer in data["layers"]:
            lines += [
                f"- {layer['layer_id']}: {layer['note_count']} {layer['note_kind']}.",
                f"  - Note data: `{layer['notes']}`.",
                f"  - MIDI: `{layer['midi']}`.",
            ]
            if layer.get("guitar_from_mix") is True:
                lines.append(
                    "  - Verified separated-guitar decoder used; release candidates remain unreviewed."
                )
        return lines
    if step == "harmony":
        lines = [
            f"- Global key in DSP source: {data['key_candidate'] or 'unconfirmed'}.",
            "- Local key candidates:",
        ]
        for row in data["local_key_candidates"]:
            lines.append(
                f"  - Bars {row['start_bar']}–{row['end_bar']}: {row['name']}."
            )
        if not data["local_key_candidates"]:
            lines.append("  - Unconfirmed.")
        lines.append("- Ensemble chord candidates (bar.step uses the saved grid):")
        chords = [
            f"{row['bar']}.{row['step']}: {row['symbol']}"
            for row in data["ensemble_chord_candidates"]
        ]
        lines += [
            "  - " + " | ".join(chords[i : i + 8]) for i in range(0, len(chords), 8)
        ]
        if not chords:
            lines.append("  - Unconfirmed.")
        return lines + [f"- Full per-track chord evidence: `{data['source_path']}`."]
    if step in ("guitar_fx", "vocal_fx"):
        lines = [
            f"- Estimated from the {data['stem']} stem; times use the prepared clock."
        ]
        for window in data["windows"]:
            start = window["start"]
            end = start + window["duration"]
            lines.append(f"- {start:.3f}–{end:.3f} s: {window['status']}.")
            if "unconfirmed" in window:
                lines.append(f"  - {window['unconfirmed']}.")
            else:
                if window.get("schema") == 4:
                    lines.append(
                        "  - Schema-4 Tune detector opt-in; singer-dependent candidate."
                    )
                fields = (
                    ("estimates", "quad_cortex")
                    if step == "guitar_fx"
                    else (
                        "presence",
                        "mantra_fields",
                        "parameter_methods",
                        "limitations",
                    )
                )
                for key in fields:
                    lines.append(f"  - {key}: `{compact(window[key])}`.")
        return lines
    if step == "guitar_tone":
        lines = []
        for part in data["parts"]:
            lines.append(
                f"- {part['stem']}: requested window {part['start']:.3f} s + {part['duration']:.3f} s; {part['selection']}."
            )
            if "unconfirmed" in part:
                lines.append(f"  - Unconfirmed: {part['unconfirmed']}.")
                continue
            lines += [
                f"  - Actual compared duration: {part['duration_s']} s.",
                f"  - DI: `{part['di']}`; mode {part['probe_mode']}; independence {part['probe_independence']}.",
                f"  - Proxy loss initial / matched reload: {part['initial_loss']} / {part['matched_reload_loss']}.",
                f"  - QC block candidates: `{compact(part['qc'])}`.",
                f"  - Full renderer receipt: `{part['report_path']}`.",
            ]
        return lines
    if step == "synth_tone":
        selected = data.get("selected_source") or {}
        interval = data["excerpt"]
        return [
            f"- Matcher status: {data['status']}.",
            f"- Representative window: {interval['start']}–{interval['end']} s.",
            f"- Factory source candidate: {selected.get('source', 'unconfirmed')}.",
            f"- A/B comparison: `{compact(data['comparison'])}`.",
            *([f"- Source stem: {data['stem']}."] if data.get("stem") else []),
        ]
    if step == "arrangement":
        lines = [
            f"- Non-band coverage: {data['non_band_coverage']}.",
            f"- Allocation status: {data['allocation']['status']}.",
            (
                f"- Arrangement transcription backend: {data['requested_backend'] or 'unconfirmed'}; "
                f"note model status: {data['note_model_status'] or 'unconfirmed'}."
            ),
            f"- Arrangement source key candidate: {data['arrangement_key_candidate'] or 'unconfirmed'}.",
        ]
        for name, entry in data["source_decisions"].items():
            players = [
                f"{r['player']} ({r['instrument']})" for r in entry["assignments"]
            ]
            lines += [
                (
                    f"- {name}: {compact(entry['decisions'])}; "
                    f"performer/setup candidates: {', '.join(players) or 'unconfirmed'}."
                ),
            ]
        if "separated_guitar_decoder_parts" in data:
            parts = data["separated_guitar_decoder_parts"]
            lines.append(
                f"- Verified separated-guitar decoder parts: {', '.join(parts) or 'unconfirmed'}."
            )
        if data.get("tsumugi_synth_models"):
            lines.append(
                f"- Arrangement Tsumugi synth checkpoints: `{compact(data['tsumugi_synth_models'])}`."
            )
        if data.get("requested_synth_pitch"):
            option = data["requested_synth_pitch"]
            label = (
                "applied"
                if data.get(f"synth_pitch_{option}") is True
                else "unconfirmed"
            )
            lines.append(f"- Arrangement synth pitch opt-in {option}: {label}.")
        if "guitar_technique_candidates" in data:
            marks = data["guitar_technique_candidates"]
            lines.append(
                "- Guitar technique candidates (not confirmed playing instructions):"
            )
            if marks:
                lines.extend(
                    f"  - {row['instrument']}, bar {row['bar']}: `{compact(row['marks'])}`."
                    for row in marks
                )
            else:
                lines.append(
                    "  - Unconfirmed. Studio only emits these cues for a dedicated, "
                    "unprepared guitar recording matching the reference audio; "
                    "prepared/separated song inputs do not meet that gate."
                )
        return lines + [
            f"- Full phrase decisions and practice artifacts: `{data['review_path']}`.",
            f"- Model-assisted source and chord evidence: `{data['analysis_source_path']}`.",
        ]
    return [
        "```json",
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        "```",
    ]


def note(config: Record, evidence: Record, order: list[str]) -> str:
    validate_order({"evidence_order": order}, evidence)
    lines = [
        f"# {config['title']}",
        "",
        f"Recording: {config['version']} ({config['kind']})",
        "",
        f"- Audio: `{config['audio']['path']}`",
        f"- Audio SHA-256: `{config['audio']['sha256']}`",
        f"- Intended note: `analysis/{config['artist_song']}/{config['version']}.md`",
        "- Draft; human listening and review pending. Null means unconfirmed.",
        "",
        "## Existing findings (machine candidates only)",
        "",
    ]
    for identifier in order:
        item = evidence[identifier]
        provenance = item["provenance"]
        lines += [
            f"### {item['heading']} — [{identifier}]",
            "",
            f"Evidence: `../../{identifier}/evidence.json`",
            "",
            *claim_lines(identifier.split("/")[0], item["values"]),
            "",
            f"Method: {provenance['tool']}; commit: {provenance['git_commit']}",
            f"Status: {provenance['status']}; model hash: {provenance['model_hash'] or 'unconfirmed'}.",
            (
                f"Source interval (input seconds): {item['provenance']['source_time_range']['start']}"
                f"–{item['provenance']['source_time_range']['end']}."
            ),
            "Analyst: Music Lab tools. Confidence: not globally calibrated. Reviewer: pending.",
            "Human listening: not verified.",
            "",
            *[f"- {limit}" for limit in item["limits"]],
            "",
        ]
    lines += [
        "## Open questions",
        "",
        "- Confirm source and musical bounds, instrument presence, note events and chord/key labels.",
        "- Audition FX and synth patch candidates; verify band coverage and physical playability.",
        "- Unmeasured layers and fields are unconfirmed, not absent.",
        "",
    ]
    return "\n".join(lines)


def prompt_text(evidence: Record) -> str:
    return (
        "Order this song note's measured evidence for band copying and tone setup. "
        'Return ONLY a JSON object of the form {"evidence_order":["id", ...]}. '
        "Include every exact evidence ID once. Prefer dependencies before conclusions. "
        "Do not infer any pitches, effects, gear, times, or missing values. "
        "All values and limitations are rendered verbatim from evidence.\n\n"
        + json.dumps(evidence, ensure_ascii=False, allow_nan=False)
    )


def local_synthesis(endpoint: str, model: str, prompt: str) -> Record:
    address = urlsplit(endpoint)
    if (
        address.scheme not in {"http", "https"}
        or not address.hostname
        or address.username
    ):
        raise ValueError(
            "Supply a local HTTP(S) OpenAI-compatible completions endpoint"
        )
    host = address.hostname
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(
                "Use localhost or a private IP, not a public service"
            ) from exc
        if not (ip.is_private or ip.is_loopback or ip.is_link_local):
            raise ValueError("Local synthesis cannot use a public service")
    request = urllib.request.Request(
        endpoint,
        json.dumps(
            {
                "model": model,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode(),
        {"Content-Type": "application/json"},
    )

    # No proxy or redirect can forward the evidence to a public service.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args: Any, **kwargs: Any) -> None:
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=180) as reply:
        data = json.load(reply)
    result = json.loads(data["choices"][0]["message"]["content"])
    if not isinstance(result, dict):
        raise TypeError("Synthesis response must be a JSON object")
    return result


def draft(
    run: Path, config: Record, evidence: Record, endpoint: str | None, model: str | None
) -> Path:
    folder = run / "drafts" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    folder.mkdir(parents=True)
    save(folder / "claims.json", evidence)
    save(
        folder / "evidence-index.json",
        {
            identifier.split("/")[0]: str(run / identifier / "evidence.json")
            for identifier in evidence
        },
    )
    prompt = prompt_text(evidence)
    publish(folder / "synthesis-prompt.txt", prompt)
    order = list(evidence)
    synthesis = {
        "method": "deterministic; calling-agent prompt saved",
        "evidence_order": order,
    }
    if endpoint and model:
        try:
            selection = local_synthesis(endpoint, model, prompt)
            order = validate_order(selection, evidence)
            synthesis = {
                "method": "local endpoint",
                "model": model,
                "evidence_order": order,
            }
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            synthesis["local_error"] = str(exc)
    save(folder / "synthesis.json", synthesis)
    target = folder / "draft.md"
    publish(target, note(config, evidence, order))
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run", help="Create or resume one immutable analysis run")
    run.add_argument("audio", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--artist-song", type=validate_slug, required=True)
    run.add_argument("--version", type=validate_slug, required=True)
    run.add_argument("--title", required=True)
    run.add_argument("--kind", choices=("studio", "live"), required=True)
    run.add_argument("--source-url")
    run.add_argument("--start", type=float)
    run.add_argument("--end", type=float)
    run.add_argument("--bpm", type=float, help="Explicitly known tempo")
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--assets-root",
        type=Path,
        default=Path(
            os.environ.get("MCOPY_ASSETS_ROOT", Path.home() / "Projects/dev/music-lab/studio")
        ),
    )
    run.add_argument("--studio-python", type=Path)
    run.add_argument("--tone-python", type=Path)
    run.add_argument(
        "--model-lock", type=Path, help="Directory containing sep.lock/sep.reserved"
    )
    run.add_argument("--separation-model")
    run.add_argument("--targets", nargs="+")
    run.add_argument("--recording-bundle", type=Path, help="Existing verified manifest")
    run.add_argument(
        "--stem-bundle", type=Path, help="Existing matching verified stem manifest"
    )
    run.add_argument("--guitar-calibration", type=Path)
    run.add_argument(
        "--guitar-tone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add inverse tone evidence when a DI library is supplied (default enabled)",
    )
    run.add_argument(
        "--guitar-probe-library",
        type=Path,
        help="Independent DI library JSON required for guitar tone matching",
    )
    vocal_calibration = run.add_mutually_exclusive_group()
    vocal_calibration.add_argument("--vocal-calibration", type=Path)
    vocal_calibration.add_argument(
        "--vocal-tune-calibration",
        type=Path,
        help="Opt into the schema-4 separated-vocal Tune detector",
    )
    synth_pitch = run.add_mutually_exclusive_group()
    synth_pitch.add_argument(
        "--synth-pitch-ranker",
        dest="synth_pitch",
        action="store_const",
        const="ranker",
        help="Opt into the MiniFreak pitch ranker",
    )
    synth_pitch.add_argument(
        "--synth-pitch-combined",
        dest="synth_pitch",
        action="store_const",
        const="combined",
        help="Opt into the guarded general synth pitch decoder",
    )
    run.add_argument("--synth-factory-list", type=Path)
    run.add_argument("--local-endpoint")
    run.add_argument("--local-model")
    synth = sub.add_parser("synthesize", help="Render a calling-agent evidence order")
    synth.add_argument("draft", type=Path, help="Directory containing claims.json")
    synth.add_argument("selection", type=Path, help="Calling-agent JSON response")
    args = parser.parse_args()
    try:
        if args.action == "synthesize":
            root = args.draft.parent.parent.resolve()
            config = read(root / "run.json")
            verify_files([config["audio"]])
            index = read(args.draft / "evidence-index.json")
            results = {}
            for name, path in index.items():
                receipt = Path(path).resolve()
                if (
                    receipt.parent.parent.parent != root
                    or receipt.parent.parent.name != name
                ):
                    raise ValueError(
                        f"Evidence index points outside its run or step: {receipt}"
                    )
                results[name] = load_evidence(receipt, config)
            ids = {record["id"] for record in results.values()}
            if any(set(record["dependencies"]) - ids for record in results.values()):
                raise ValueError("Evidence index has inconsistent dependencies")
            evidence = claims(results)
            if read(args.draft / "claims.json") != evidence:
                raise ValueError("Claims do not match saved evidence")
            order = validate_order(read(args.selection), evidence)
            target = (
                args.draft / f"agent-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.md"
            )
            publish(target, note(config, evidence, order))
            print(target)
            return 0
        if bool(args.local_endpoint) != bool(args.local_model):
            raise ValueError("Supply both local endpoint and model, or neither")
        if args.stem_bundle and not args.recording_bundle:
            raise ValueError("Stem reuse requires its recording bundle")
        if args.recording_bundle and (args.start is not None or args.end is not None):
            raise ValueError("Existing recording bundle defines the source interval")
        output = args.output.absolute()
        assets = args.assets_root.resolve()
        checkpoint = assets / "models/basic-pitch/nmp.onnx"
        synth_checkpoint = assets / "models/transcription/other_v1_5.pth"
        targets = args.targets or (LIVE_TARGETS if args.kind == "live" else DEFAULT_TARGETS)
        stem_bundle = file_record(args.stem_bundle) if args.stem_bundle else None
        stem_names = read(Path(stem_bundle["path"]))["stems"] if stem_bundle else targets
        if stem_bundle:
            verify_files([stem_bundle])
        automatic_synth = not args.synth_pitch and any(
            stem_label(name) in SYNTH_LABELS for name in stem_names
        )
        configuration: Record = {
            "schema_version": 1,
            "audio": file_record(args.audio),
            "artist_song": args.artist_song,
            "version": args.version,
            "title": args.title,
            "kind": args.kind,
            "source_url": args.source_url,
            "start": args.start,
            "end": args.end,
            "bpm": args.bpm,
            "assets": str(assets),
            "studio_python": str(
                (args.studio_python or assets / ".venv/bin/python").absolute()
            ),
            "tone_python": str(
                (args.tone_python or assets.parent / "tone/.venv/bin/python").absolute()
            ),
            "separation_model": args.separation_model
            or (LIVE_MODEL if args.kind == "live" else DEFAULT_MODEL),
            "targets": targets,
            "checkpoint": file_record(checkpoint) if checkpoint.is_file() else None,
            "stem_bundle": stem_bundle,
            "tsumugi_synth_checkpoint": (
                file_record(synth_checkpoint)
                if automatic_synth and synth_checkpoint.is_file()
                else None
            ),
            "guitar_tone_enabled": args.guitar_tone,
            "synth_pitch": args.synth_pitch,
        }
        for key in (
            "recording_bundle",
            "guitar_calibration",
            "vocal_calibration",
            "vocal_tune_calibration",
            "guitar_probe_library",
            "synth_factory_list",
        ):
            path = getattr(args, key)
            configuration[key] = file_record(path) if path else None
        if (
            args.vocal_tune_calibration
            and read(args.vocal_tune_calibration).get("schema") != 4
        ):
            raise ValueError("The Tune opt-in requires a schema-4 vocal calibration")
        if (
            args.vocal_calibration
            and not args.resume
            and read(args.vocal_calibration).get("schema") != 3
        ):
            raise ValueError(
                "--vocal-calibration requires schema 3; use --vocal-tune-calibration for schema 4"
            )
        library = configuration["guitar_probe_library"]
        configuration["guitar_probe_files"] = (
            probe_files(Path(library["path"])) if library else []
        )
        if args.resume:
            saved = read(output / "run.json")
            if "tsumugi_synth_checkpoint" not in saved:
                configuration.pop("tsumugi_synth_checkpoint")
            previous: Record = {
                "guitar_tone_enabled": args.guitar_tone,
                "synth_pitch": None,
                "vocal_tune_calibration": None,
                "guitar_probe_library": None,
                "guitar_probe_files": [],
            } | saved
            if not automatic_synth and "tsumugi_synth_checkpoint" in previous:
                # The earlier bundle-presence rule pinned unused weights.
                previous["tsumugi_synth_checkpoint"] = None
            if previous != configuration:
                raise ValueError("Resume requires the identical input and run options")
        else:
            output.mkdir(parents=True)
            save(output / "run.json", configuration)
        with run_lock(output):
            runner = Pipeline(output, configuration, args.model_lock)
            results = runner.run()
            target = draft(
                output,
                configuration,
                claims(results),
                args.local_endpoint,
                args.local_model,
            )
            print(target)
        return 0 if all(r["status"] == "complete" for r in results.values()) else 2
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
