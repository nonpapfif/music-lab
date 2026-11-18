"""File-based session repository and bounded background job executor."""

import json
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, TypedDict

from rearrange_studio.audit import AuditLog, safe_message

ROOT = Path(__file__).resolve().parents[1]
Data = dict[str, Any]
ID = re.compile(r"[0-9a-f]{32}")
MAX_BYTES = 256 * 1024 * 1024


def read(path: Path) -> Data:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: Data) -> None:
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


Status = Literal["queued", "analyzing", "rendering", "ready", "failed", "interrupted"]


class SessionSummary(TypedDict):
    id: str
    title: str
    revision: int
    status: Status


class RunRepository:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def folder(self, key: str) -> Path:
        if (
            not ID.fullmatch(key)
            or (self.root / key).is_symlink()
            or not (self.root / key / "session.json").is_file()
        ):
            raise KeyError("Session not found")
        return self.root / key

    def create(self, title: str, key: str) -> tuple[Path, Data]:
        folder = self.root / key
        folder.mkdir()
        state = {
            "id": key,
            "title": title,
            "status": "queued",
            "revision": 0,
            "media": {},
            "arrangements": [],
            "error": None,
        }
        save(folder / "session.json", state)
        return folder, state

    def state(self, key: str) -> Data:
        return read(self.folder(key) / "session.json")

    def analysis_file(self, key: str, analysis_id: str | None, track: str | None = None) -> Path:
        state = self.state(key)
        chosen = analysis_id or state.get("analysis_id")
        if not chosen or not ID.fullmatch(chosen):
            raise KeyError("Unknown analysis")
        archives = {entry["id"]: entry for entry in state.get("analyses", [])}
        allowed = (
            {v.get("analysis_id") for v in state["arrangements"]}
            | {state.get("analysis_id")}
            | set(archives)
        )
        if chosen not in allowed:
            raise KeyError("Unknown analysis")
        folder = self.folder(key) / chosen
        if track is None:
            relative = "source.json"
        else:
            try:
                relative = archives[chosen]["midi"][track]["path"]
            except KeyError as exc:
                raise KeyError("Unknown source MIDI") from exc
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise KeyError("Missing source artifact")
        return path

    def artifact(self, key: str, name: str, variant: str | None = None) -> Path:
        state = self.state(key)
        if variant is None:
            rel = state["media"].get(name)
        else:
            rel = next(
                (
                    f"{variant}/{name}"
                    for item in state["arrangements"]
                    if item["id"] == variant and name in item["files"]
                ),
                None,
            )
        directory = self.folder(key)
        path = (directory / rel).resolve() if rel else None
        if path is None or not path.is_relative_to(directory) or not path.is_file():
            raise KeyError("Artifact not found")
        return path

    def update(self, folder: Path, **updates: Any) -> Data:
        with self.lock:
            state = read(folder / "session.json")
            state.update(updates)
            save(folder / "session.json", state)
            return state


class JobExecutor:
    def __init__(self, repository: RunRepository, audit: AuditLog):
        self.repository = repository
        self.audit = audit
        self.active: set[str] = set()
        self.reserved: set[str] = set()
        self.workers = ThreadPoolExecutor(max_workers=2)
        self.lock = threading.RLock()

    def close(self) -> None:
        self.workers.shutdown(wait=True)

    def check_capacity(self) -> None:
        if len(self.active) + len(self.reserved) >= 4:
            raise RuntimeError("Processing queue is full. Try again shortly.")

    @contextmanager
    def admission(self) -> Iterator[str]:
        key = uuid.uuid4().hex
        with self.lock:
            self.check_capacity()
            self.reserved.add(key)
        try:
            yield key
        finally:
            with self.lock:
                self.reserved.discard(key)

    def state(self, key: str) -> Data:
        with self.lock:
            state = self.repository.state(key)
            if (
                state["status"] in {"analyzing", "rendering", "queued"}
                and key not in self.active
                and key not in self.reserved
            ):
                state.update(
                    status="interrupted", error="Processing was interrupted. Retry the job."
                )
            return state

    def run(
        self,
        folder: Path,
        phase: str,
        work: Callable[[], Data],
        expected: int | None = None,
        backend: str | None = None,
        admission: str | None = None,
    ) -> Future[None]:
        key = folder.name

        def execute() -> None:
            failure: Exception | None = None
            updates: Data = {}
            try:
                updates = work()
            except Exception as exc:  # noqa: BLE001 - preserve the stage failure in its job record
                failure = exc
            with self.lock:
                try:
                    if failure is not None:
                        self.audit.record(
                            key,
                            phase,
                            "failed",
                            error=failure,
                            revision=state["revision"],
                            backend=backend,
                        )
                        self.repository.update(folder, status="failed", error=safe_message(failure))
                    else:
                        final = self.repository.update(
                            folder, **updates, status="ready", error=None
                        )
                        self.audit.record(
                            key, phase, "ready", revision=final["revision"], backend=backend
                        )
                finally:
                    self.active.discard(key)

        with self.lock:
            state = self.repository.state(key)
            if key in self.active or (expected is not None and expected != state["revision"]):
                raise RuntimeError("Session changed. Reload it before editing.")
            if admission is None:
                if key in self.reserved:
                    raise RuntimeError("This session is still being imported.")
                self.check_capacity()
            elif admission != key or admission not in self.reserved:
                raise RuntimeError("Invalid admission.")
            backend = backend or state.get("backend")
            self.active.add(key)
            self.reserved.discard(key)
            try:
                self.audit.record(
                    key, phase, "started", revision=state["revision"], backend=backend
                )
                self.repository.update(folder, status=phase, error=None)
                return self.workers.submit(execute)
            except Exception as exc:
                self.active.discard(key)
                try:
                    self.repository.update(folder, status="failed", error=safe_message(exc))
                except OSError as storage_error:
                    exc.add_note(f"Could not persist failure: {safe_message(storage_error)}")
                try:
                    self.audit.record(
                        key, phase, "failed", revision=state["revision"], backend=backend, error=exc
                    )
                except OSError as audit_error:
                    exc.add_note(f"Could not record audit: {safe_message(audit_error)}")
                raise
