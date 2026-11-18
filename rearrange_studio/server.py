"""Loopback HTTP adapter for the rehearsal workspace."""

import mimetypes
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as FormFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from rearrange_studio.audit import safe_message
from rearrange_studio.service import AnalysisOptions, ArrangementRequest, Recording, StudioService
from rearrange_studio.store import MAX_BYTES, ROOT, Data, SessionSummary
from rearrange_studio.workflow import presets

HOSTS = {"127.0.0.1", "localhost", "::1"}
MIME = {
    ".mid": "audio/midi",
    ".musicxml": "application/vnd.recordare.musicxml+xml",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".md": "text/markdown",
}


def serve_file(path: Path, download: bool = False) -> FileResponse:
    mime = MIME.get(path.suffix, mimetypes.guess_type(path.name)[0])
    return FileResponse(path, media_type=mime, filename=path.name if download else None)


def create_app(root: Path) -> FastAPI:
    sessions = StudioService(root)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        sessions.jobs.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.sessions = sessions

    @app.middleware("http")
    async def boundary(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        job = uuid.uuid4().hex
        parts = request.url.path.split("/")
        if len(parts) > 3 and re.fullmatch("[0-9a-f]{32}", parts[3]):
            job = parts[3]
        request.state.job = job
        try:
            host = request.url.hostname
            origin = request.headers.get("origin")
            if host not in HOSTS or (origin and urlsplit(origin).netloc != request.url.netloc):
                raise HTTPException(403, "Only local studio requests are allowed.")
            if request.method in {"POST", "PUT"}:
                length = request.headers.get("content-length")
                limit = MAX_BYTES if request.url.path == "/api/runs" else 8 * 1024 * 1024
                if length is None or "transfer-encoding" in request.headers:
                    raise HTTPException(411, "Content-Length is required.")
                if not length.isdecimal() or int(length) > limit:
                    raise HTTPException(413, "Request exceeds the upload limit.")
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001 - record failures at the execution boundary
            sessions.audit.record(job, "http", "failed", error=exc)
            status = exc.status_code if isinstance(exc, HTTPException) else 500
            return JSONResponse({"detail": safe_message(exc)}, status_code=status)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        sessions.audit.record(request.state.job, "http", "rejected", error=exc)
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        sessions.audit.record(
            request.state.job, "validation", "failed", error=ValueError("Invalid request fields")
        )
        return JSONResponse({"detail": "Invalid request fields"}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError) -> JSONResponse:
        sessions.audit.record(request.state.job, "lookup", "rejected", error=exc)
        return JSONResponse({"detail": "Session or artifact not found"}, status_code=404)

    @app.exception_handler(RuntimeError)
    async def conflict(request: Request, exc: RuntimeError) -> JSONResponse:
        sessions.audit.record(request.state.job, "operation", "rejected", error=exc)
        return JSONResponse({"detail": safe_message(exc)}, status_code=409)

    @app.exception_handler(ValueError)
    async def invalid_input(request: Request, exc: ValueError) -> JSONResponse:
        sessions.audit.record(request.state.job, "validation", "rejected", error=exc)
        return JSONResponse({"detail": safe_message(exc)}, status_code=422)

    @app.post("/api/client-error", status_code=202)
    def client_error(payload: Data) -> Data:
        correlation = str(payload.get("session", ""))
        if not re.fullmatch("[0-9a-f]{32}", correlation):
            correlation = uuid.uuid4().hex
        issue = str(payload.get("message", "Client error"))[:250]
        sessions.audit.record(correlation, "ui", "failed", error=ValueError(issue))
        return {"recorded": True}

    @app.get("/api/profiles")
    def profiles() -> dict[str, Data]:
        return presets()

    @app.get("/api/runs", response_model=None)
    def runs() -> list[SessionSummary]:
        return sessions.library()

    @app.post("/api/demo", status_code=202)
    def demo() -> Data:
        return {"id": sessions.demo().key}

    @app.post("/api/runs", status_code=202)
    async def upload(request: Request) -> Data:
        with sessions.jobs.admission() as key:
            async with request.form(max_files=9, max_fields=6) as form:
                reference = form.get("audio")
                if not isinstance(reference, FormFile):
                    raise HTTPException(422, "Choose a reference recording.")
                options = AnalysisOptions(
                    str(form.get("backend", "auto")),
                    int(str(form.get("meter", "4"))),
                    float(str(form["bpm"])) if form.get("bpm") else None,
                    float(str(form["first_downbeat"])) if form.get("first_downbeat") else None,
                    int(str(form.get("steps_per_beat", 2))),
                )
                stems = [
                    (name[5:], Recording(item.filename or "", item.file))
                    for name, item in form.multi_items()
                    if isinstance(item, FormFile) and name.startswith("stem.")
                ]
                job = await run_in_threadpool(
                    sessions.import_reserved,
                    key,
                    Recording(reference.filename or "", reference.file),
                    stems,
                    options,
                )
                return {"id": job.key}

    @app.get("/api/runs/{key}")
    def session(key: str) -> Data:
        return sessions.detail(key)

    @app.get("/api/runs/{key}/status")
    def status(key: str) -> Data:
        state = sessions.jobs.state(key)
        return {k: state[k] for k in ("id", "status", "revision", "error")}

    @app.get("/api/runs/{key}/audit")
    def audit(key: str) -> list[dict[str, object]]:
        sessions.repo.folder(key)
        return sessions.audit.events(key)

    @app.get("/api/runs/{key}/original")
    def original(key: str, analysis_id: str | None = None) -> FileResponse:
        return serve_file(sessions.repo.analysis_file(key, analysis_id), True)

    @app.get("/api/runs/{key}/analysis/{analysis_id}/midi/{track}")
    def source_midi(key: str, analysis_id: str, track: str) -> FileResponse:
        return serve_file(sessions.repo.analysis_file(key, analysis_id, track), True)

    @app.post("/api/runs/{key}/reanalyze", status_code=202)
    def reanalyze(key: str, payload: Data) -> Data:
        if type(payload.get("revision")) is not int:
            raise ValueError("Supply the current revision.")
        options = AnalysisOptions(
            str(payload.get("backend", "auto")),
            int(str(payload.get("meter", 4))),
            float(str(payload["bpm"])) if payload.get("bpm") not in (None, "") else None,
            float(str(payload["first_downbeat"]))
            if payload.get("first_downbeat") not in (None, "")
            else None,
            int(str(payload.get("steps_per_beat", 2))),
        )
        return {"id": sessions.reanalyze(key, payload["revision"], options).key}

    @app.post("/api/runs/{key}/retry", status_code=202)
    def retry(key: str) -> Data:
        return {"id": sessions.retry(key).key}

    @app.post("/api/runs/{key}/arrange", status_code=202)
    def render(key: str, payload: Data) -> Data:
        if (
            type(payload.get("revision")) is not int
            or not isinstance(payload.get("profile"), dict)
            or not isinstance(payload.get("edits", []), list)
        ):
            raise ValueError("Expected revision, profile and phrase edits.")
        request = ArrangementRequest(
            payload["revision"], payload["profile"], payload.get("edits", [])
        )
        return {"id": sessions.render(key, request).key}

    @app.get("/api/runs/{key}/media/{name}")
    def media(key: str, name: str) -> FileResponse:
        return serve_file(sessions.repo.artifact(key, name))

    @app.get("/api/runs/{key}/variants/{variant}/{name:path}")
    def artifact(key: str, variant: str, name: str, download: bool = False) -> FileResponse:
        return serve_file(sessions.repo.artifact(key, name, variant), download)

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
    return app
