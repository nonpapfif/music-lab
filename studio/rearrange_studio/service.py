"""Application facade for command-line arrangement."""

import math
import re
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TypedDict

from acoustic.meter_map import validate_meter_map
from acoustic.transcription_instruments import source_family, validate_transcription_choices
from rearrange_studio.audit import AuditLog, safe_message
from rearrange_studio.store import MAX_BYTES, Data, JobExecutor, RunRepository, SessionSummary, read
from rearrange_studio.workflow import analyze, arrange, reviewed_source, staff_map

AUDIO = {
    ".wav",
    ".wave",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".aiff",
    ".aif",
    ".opus",
    ".mp4",
    ".webm",
}
DEFAULT_STEPS_PER_BEAT = 4


@dataclass(frozen=True)
class Recording:
    name: str
    stream: BinaryIO


@dataclass(frozen=True)
class AnalysisOptions:
    backend: str = "auto"
    meter: int = 4
    bpm: float | None = None

    first_downbeat: float | None = None
    # Omission selects the new-session default, or retains a saved session's grid.
    steps_per_beat: int | None = None
    prepared_reference: Data | None = None
    tsumugi_bass: bool | None = None
    synth_pitch_ranker: bool | None = None
    guitar_palm_mute: bool | None = None
    guitar_mix_provenance: Data | None = None
    guitar_pull_off: bool | None = None
    synth_pitch_combined: bool | None = None
    tsumugi_guitar: bool | None = None
    tsumugi_synth: bool | None = None
    tsumugi_keys: bool | None = None
    meter_map: Data | None = None

    def validate(self) -> None:
        validate_meter_map(self.meter_map, self.steps_per_beat)
        validate_transcription_choices(
            tsumugi_synth=self.tsumugi_synth,
            synth_pitch_ranker=self.synth_pitch_ranker,
            synth_pitch_combined=self.synth_pitch_combined,
            tsumugi_guitar=self.tsumugi_guitar,
            guitar_palm_mute=self.guitar_palm_mute,
            guitar_pull_off=self.guitar_pull_off,
        )
        if self.backend not in {"dsp", "auto", "demucs", "demucs-6s"} or not 1 <= self.meter <= 16:
            raise ValueError("Invalid backend or meter.")
        if self.steps_per_beat is not None and self.steps_per_beat not in (1, 2, 4):
            raise ValueError("Choose 1, 2 or 4 steps per beat.")
        if self.bpm is not None and not 4 <= self.bpm <= 300:
            raise ValueError("Tempo must be between 4 and 300.")
        if self.first_downbeat is not None and (
            not math.isfinite(self.first_downbeat) or self.first_downbeat < 0
        ):
            raise ValueError("First downbeat must be a nonnegative time in seconds.")


class Edit(TypedDict):
    id: str
    bar: int
    cells: list[list[int]] | None
    required: bool


@dataclass(frozen=True)
class ArrangementRequest:
    revision: int
    profile: Data
    edits: list[Edit]


@dataclass(frozen=True)
class Job:
    key: str
    future: Future[None]


class StudioService:
    def __init__(self, root: Path):
        self.repo = RunRepository(root)
        self.audit = AuditLog(self.repo.root)
        self.jobs = JobExecutor(self.repo, self.audit)

    def submit(
        self,
        directory: Path,
        stage: str,
        work: Callable[[], Data],
        revision: int,
        backend: str | None = None,
        admission: str | None = None,
    ) -> Job:
        return Job(
            directory.name, self.jobs.run(directory, stage, work, revision, backend, admission)
        )

    def demo(self) -> Job:
        with self.jobs.admission() as key:
            directory, _ = self.repo.create("Window Steps", key)
            state = self.repo.update(directory, demo=True, backend="authored")
            return self.submit(
                directory, "analyzing", lambda: analyze(directory, state), 0, admission=key
            )

    def import_audio(
        self, mix: Recording, stems: list[tuple[str, Recording]], options: AnalysisOptions
    ) -> Job:
        with self.jobs.admission() as key:
            return self.import_reserved(key, mix, stems, options)

    def import_reserved(
        self, key: str, mix: Recording, stems: list[tuple[str, Recording]], options: AnalysisOptions
    ) -> Job:
        try:
            options.validate()
            if options.meter_map and options.prepared_reference:
                raise ValueError("Use the prepared clock or a new meter map, not both")
            families = {source_family(name) for name, _ in stems}
            if stems:
                for family in ("bass", "guitar", "synth", "keys"):
                    if getattr(options, f"tsumugi_{family}") and family not in families:
                        raise ValueError(f"Tsumugi {family} transcription requires a {family} stem")
        except (TypeError, ValueError) as exc:
            self.audit.record(key, "import", "failed", backend=options.backend, error=exc)
            raise
        title = (
            options.prepared_reference["title"]
            if options.prepared_reference
            else Path(mix.name).stem
        )
        directory, _ = self.repo.create(title[:120], key)
        remaining = MAX_BYTES

        def copy_recording(file: Recording, slug: str) -> str:
            nonlocal remaining
            suffix = Path(file.name).suffix.lower()
            if suffix not in AUDIO:
                raise ValueError("Choose a supported audio file.")
            path = directory / (slug + suffix)
            with path.open("xb") as dest:
                while chunk := file.stream.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("Audio exceeds the upload limit.")
                    dest.write(chunk)
            return path.name

        try:
            if len(stems) > 8:
                raise ValueError("Supply at most eight aligned stems.")
            reference = copy_recording(mix, "reference")
            paths = {}
            for label, file in stems:
                if not re.fullmatch(r"[a-z0-9_-]{1,40}", label) or label in paths:
                    raise ValueError("Each stem needs a unique label.")
                paths[label] = copy_recording(file, "stem-" + label)
            selected_map = (
                options.prepared_reference["timeline"].get("meter_map")
                if options.prepared_reference
                else options.meter_map
            )
            state = self.repo.update(
                directory,
                inputs={"mix": reference, "stems": paths},
                backend=options.backend,
                bpm=options.bpm,
                meter=options.meter,
                first_downbeat=options.first_downbeat,
                steps_per_beat=(
                    options.prepared_reference["timeline"]["steps_per_beat"]
                    if options.prepared_reference
                    else options.steps_per_beat or DEFAULT_STEPS_PER_BEAT
                ),
                **({"meter_map": selected_map} if selected_map else {}),
                **({"synth_pitch_ranker": True} if options.synth_pitch_ranker else {}),
                **({"guitar_palm_mute": True} if options.guitar_palm_mute is True else {}),
                **({"guitar_pull_off": True} if options.guitar_pull_off is True else {}),
                **({"synth_pitch_combined": True} if options.synth_pitch_combined else {}),
                **(
                    {"guitar_mix_provenance": options.guitar_mix_provenance}
                    if options.guitar_mix_provenance
                    else {}
                ),
                **{
                    flag: True
                    for flag in ("tsumugi_bass", "tsumugi_guitar", "tsumugi_keys")
                    if getattr(options, flag)
                },
                **(
                    {"tsumugi_synth": options.tsumugi_synth}
                    if options.tsumugi_synth is not None or "synth" in families
                    else {}
                ),
                **(
                    {"prepared_reference": options.prepared_reference}
                    if options.prepared_reference
                    else {}
                ),
            )
        except (ValueError, OSError) as exc:
            for staged in directory.iterdir():
                if staged.name != "session.json" and staged.is_file():
                    staged.unlink()
            self.audit.record(
                directory.name, "import", "failed", backend=options.backend, error=exc
            )
            self.repo.update(directory, status="failed", error=safe_message(exc))
            raise
        return self.submit(
            directory, "analyzing", lambda: analyze(directory, state), 0, admission=key
        )

    def retry(self, key: str) -> Job:
        directory = self.repo.folder(key)
        state = self.jobs.state(key)
        if state.get("source") or not (state.get("inputs") or state.get("demo")):
            raise RuntimeError("Retry requires an unprocessed reference.")
        return self.submit(
            directory, "analyzing", lambda: analyze(directory, state), state["revision"]
        )

    def reanalyze(self, key: str, revision: int, options: AnalysisOptions) -> Job:
        options.validate()
        directory = self.repo.folder(key)
        state = self.jobs.state(key)
        if not state.get("inputs") or revision != state["revision"]:
            raise RuntimeError("Select an uploaded reference at its current revision.")
        prepared = state.get("prepared_reference")
        # Older API imports could save the requested grid instead of the active clock's grid.
        previous = {
            **state,
            "steps_per_beat": (
                prepared["timeline"]["steps_per_beat"]
                if prepared
                else state.get("steps_per_beat", 2)
            ),
        }
        settings: Data = {
            "backend": options.backend,
            "meter": options.meter,
            "bpm": options.bpm,
            "first_downbeat": options.first_downbeat,
            "steps_per_beat": (
                options.steps_per_beat
                if options.steps_per_beat is not None
                else previous["steps_per_beat"]
            ),
        }

        if options.meter_map is not None:
            settings["meter_map"] = options.meter_map
        validate_meter_map(
            settings.get("meter_map", state.get("meter_map")), settings["steps_per_beat"]
        )
        if prepared and any(
            previous.get(name) != settings[name] for name in settings if name != "backend"
        ):
            # Keep the key: a null prepared clock still identifies prepared input.
            settings["prepared_reference"] = None
        if options.synth_pitch_ranker is not None and (
            options.synth_pitch_ranker or "synth_pitch_ranker" in state
        ):
            settings["synth_pitch_ranker"] = options.synth_pitch_ranker
        if options.guitar_palm_mute is not None and (
            options.guitar_palm_mute or "guitar_palm_mute" in state
        ):
            settings["guitar_palm_mute"] = options.guitar_palm_mute
        if options.guitar_pull_off is not None and (
            options.guitar_pull_off or "guitar_pull_off" in state
        ):
            settings["guitar_pull_off"] = options.guitar_pull_off
        if options.synth_pitch_combined is not None and (
            options.synth_pitch_combined or "synth_pitch_combined" in state
        ):
            settings["synth_pitch_combined"] = options.synth_pitch_combined
        for flag in ("tsumugi_bass", "tsumugi_guitar", "tsumugi_keys"):
            selected = getattr(options, flag)
            if selected is not None and (selected or flag in state):
                settings[flag] = selected
        if options.tsumugi_synth is not None:
            settings["tsumugi_synth"] = options.tsumugi_synth

        effective = {**state, **settings}
        validate_transcription_choices(
            tsumugi_synth=effective.get("tsumugi_synth"),
            synth_pitch_ranker=effective.get("synth_pitch_ranker"),
            synth_pitch_combined=effective.get("synth_pitch_combined"),
            tsumugi_guitar=effective.get("tsumugi_guitar"),
            guitar_palm_mute=effective.get("guitar_palm_mute"),
            guitar_pull_off=effective.get("guitar_pull_off"),
        )

        def work() -> Data:
            return {**analyze(directory, effective), **settings}

        return self.submit(directory, "analyzing", work, revision, options.backend)

    def render(self, key: str, request: ArrangementRequest) -> Job:
        directory = self.repo.folder(key)
        state = self.jobs.state(key)
        if not state.get("source") or request.revision != state["revision"]:
            raise RuntimeError("The source revision changed. Reload the session.")
        source = (
            reviewed_source(directory, state, [dict(e) for e in request.edits])
            if request.edits
            else None
        )
        return self.submit(
            directory,
            "rendering",
            lambda: arrange(directory, state, request.profile, source),
            request.revision,
        )

    def detail(self, key: str) -> Data:
        state = self.jobs.state(key)
        if "source" in state:
            state["document"] = read(self.repo.folder(key) / state["source"])
        for variant in state["arrangements"]:
            if "staves" not in variant and "profile.json" in variant["files"]:
                profile = read(self.repo.artifact(key, "profile.json", variant["id"]))
                variant["staves"] = staff_map(profile)
        return state

    def library(self) -> list[SessionSummary]:
        manifests = sorted(
            self.repo.root.glob("*/session.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        return [
            SessionSummary(
                id=state["id"],
                title=state["title"],
                status=state["status"],
                revision=state["revision"],
            )
            for p in manifests
            if re.fullmatch("[0-9a-f]{32}", p.parent.name) and not p.parent.is_symlink()
            for state in [self.jobs.state(p.parent.name)]
        ]
