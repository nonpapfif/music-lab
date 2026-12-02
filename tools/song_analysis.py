"""Read a recording note, or explicitly analyze a previously undocumented recording."""

import argparse
import base64
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from typing import IO, Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
AUDIO_TYPES = {
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
    ".m4a": "audio/m4a",
}
GOOGLE_ERROR_STATUSES = {
    "ABORTED",
    "ALREADY_EXISTS",
    "CANCELLED",
    "DATA_LOSS",
    "DEADLINE_EXCEEDED",
    "FAILED_PRECONDITION",
    "INTERNAL",
    "INVALID_ARGUMENT",
    "NOT_FOUND",
    "OUT_OF_RANGE",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "UNAUTHENTICATED",
    "UNAVAILABLE",
    "UNIMPLEMENTED",
    "UNKNOWN",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> None:
        return None


def atomic_write(path: Path, data: str, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            fp.write(data.encode())
            fp.flush()
            os.fsync(fp.fileno())
            if exclusive:
                os.link(temp, path)
            else:
                os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def api_enum(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", value):
        return value
    return None


def transport_type(error: Exception) -> str:
    if isinstance(error, URLError) and isinstance(error.reason, Exception):
        error = error.reason
    name = type(error).__name__
    number = error.errno if isinstance(error, OSError) else None
    return f"{name}, errno {number}" if type(number) is int else name


def provider_error_status(body: bytes) -> str | None:
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        return None
    error = document.get("error") if isinstance(document, dict) else None
    status = api_enum(error.get("status")) if isinstance(error, dict) else None
    return status if status in GOOGLE_ERROR_STATUSES else None


def response_object(raw: str) -> dict[str, Any]:
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise TypeError("Expected a JSON object.")
    return result


def render(record: str, saved: dict[str, str], receipt: Path) -> str:
    try:
        result = response_object(saved["raw"])
    except (TypeError, ValueError, RecursionError):
        raise ValueError(
            "Unexpected Gemini response (raw response saved in receipt). "
            f"Inspect the pending receipt at {receipt} before another call."
        ) from None
    candidate: dict[str, Any] = next(iter(result.get("candidates") or []), {})
    parts = (candidate.get("content") or {}).get("parts") or []
    notes = "\n".join(
        p["text"] for p in parts if p.get("text") and not p.get("thought")
    )
    finish_reason = candidate.get("finishReason")
    if finish_reason != "STOP" or not notes.strip():
        feedback = result.get("promptFeedback")
        block = (
            api_enum(feedback.get("blockReason"))
            if isinstance(feedback, dict)
            else None
        )
        finish = api_enum(finish_reason)
        reason = ""
        if block:
            reason = f" (block reason: {block})"
        elif finish:
            reason = f" (finish reason: {finish})"
        raise ValueError(
            f"Response incomplete{reason}. Inspect the saved response at {receipt}."
        )
    model = result.get("modelVersion") or saved["model"]
    report = (
        f"# {record}\n\nSource: {saved['source']}\n\n"
        f"- External audio: `{saved['audio']}`\n- Audio SHA-256: `{saved['sha256']}`\n"
        f"- Analyst: `{model}`, attached audio. Human listening unverified.\n\n"
        f"{notes.strip()}\n"
    )
    return report


def analyze(args: argparse.Namespace, receipt: Path) -> str:
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if "raw" in saved:
            for name in ("source", "model"):
                supplied = getattr(args, name)
                if supplied and supplied != saved[name]:
                    raise ValueError(f"Saved {name} differs. Check {receipt}.")
            if args.audio:
                path = args.audio.expanduser().resolve()
                if path.is_file():
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest != saved["sha256"]:
                        raise ValueError(f"Saved audio hash differs. Check {receipt}.")
                elif str(path) != saved["audio"]:
                    raise ValueError(
                        f"Cannot match the supplied audio path to {receipt}."
                    )
            return render(args.record, saved, receipt)
        raise ValueError(
            f"Prior submission requires inspection before another call: {receipt}"
        )

    if not args.source or not args.model or not args.audio:
        raise ValueError(
            "Supply --source, --model and --audio to analyze a new recording."
        )
    if not re.fullmatch(r"gemini-[a-zA-Z0-9.-]+", args.model):
        raise ValueError("Expected a Gemini model ID.")
    path = args.audio.expanduser().resolve(strict=True)
    mime = AUDIO_TYPES.get(path.suffix.lower())
    if not mime or path.stat().st_size > 14_000_000:
        raise ValueError(
            "Use a supported audio file under 14 MB for inline submission."
        )
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        key = (Path.home() / ".config/secrets/GEMINI_API_KEY").read_text().strip()

    if any(char in key for char in "\r\n"):
        raise ValueError("GEMINI_API_KEY must not contain a newline.")

    audio = path.read_bytes()
    digest = hashlib.sha256(audio).hexdigest()
    prompt = (
        "Analyze the entire attached recording for a band. Write concise English Markdown. "
        "Use a section table with approximate start and end times from the start of the audio. "
        "Identify audible layers, changes in guitar or keyboard texture and vocal harmonies. "
        "Distinguish clear observations from tentative interpretations. Identify uncertain "
        "boundaries or instrumentation. Do not quote lyrics or invent performer identities. "
        "Do not infer precise tuning, pedal models, time signatures or tempo without evidence. "
        f"The recording is {args.record}."
    )
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": mime,
                            "data": base64.b64encode(audio).decode("ascii"),
                        }
                    },
                ]
            }
        ]
    }
    request = Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{args.model}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    metadata = {
        "model": args.model,
        "audio": str(path),
        "sha256": digest,
        "source": args.source,
    }
    atomic_write(receipt, json.dumps(metadata), exclusive=True)
    try:
        response = build_opener(NoRedirect()).open(request, timeout=300)
    except HTTPError as exc:
        message = f"HTTP Error {exc.code}"
        try:
            with exc:
                error_body = exc.read()
        except (OSError, HTTPException, ValueError) as read_error:
            raise ValueError(
                f"{message}. Error reading response body ({transport_type(read_error)})."
            ) from None
        if exc.code in (400, 401, 402, 403, 404, 413, 429):
            receipt.unlink()
        status = provider_error_status(error_body)
        raise ValueError(f"{message}: {status}" if status else message) from None
    except (OSError, HTTPException, ValueError) as exc:
        if isinstance(exc, URLError) and isinstance(exc.reason, socket.gaierror):
            receipt.unlink()
        raise ValueError(f"Gemini request failed ({transport_type(exc)}).") from None
    try:
        with response:
            body_bytes = response.read()
    except (OSError, HTTPException, ValueError) as exc:
        raise ValueError(
            f"Error reading Gemini response ({transport_type(exc)})."
        ) from None
    try:
        raw = body_bytes.decode("utf-8")
        response_object(raw)
    except (TypeError, ValueError, RecursionError):
        metadata["raw_base64"] = base64.b64encode(body_bytes).decode("ascii")
        try:
            atomic_write(receipt, json.dumps(metadata))
        except OSError:
            detail = "could not save the raw response"
        else:
            detail = "raw response saved as raw_base64"
        raise ValueError(
            f"Unexpected Gemini response ({detail}). "
            f"Inspect the pending receipt at {receipt} before another call."
        ) from None
    metadata["raw"] = raw
    atomic_write(receipt, json.dumps(metadata))
    return render(args.record, metadata, receipt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record", help="Artist-song/version, without the .md extension."
    )
    parser.add_argument(
        "--analyze-new", action="store_true", help="Submit one new audio request."
    )
    parser.add_argument(
        "--audio", type=Path, help="External audio file for a new recording."
    )
    parser.add_argument("--model", help="Gemini API model ID for a new recording.")
    parser.add_argument("--source", help="Recording source URL or release reference.")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+/[\w-]+", args.record):
        parser.error(
            "Use artist-song/version with letters, numbers, underscores or hyphens."
        )
    dest = ROOT / "analysis" / (args.record + ".md")
    if dest.is_file():
        print(dest.read_text(), end="")
        return 0
    if not args.analyze_new:
        print(
            f"No recording note at {dest}. Check prior reports before analyzing.",
            file=sys.stderr,
        )
        return 1
    git_dir = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        text=True,
    ).strip()
    receipt = Path(git_dir) / "song-analysis" / (args.record + ".json")
    try:
        report = analyze(args, receipt)
        atomic_write(dest, report, exclusive=True)
    except FileExistsError:
        if not dest.is_file():
            raise ValueError(
                f"Recording submission already in progress. Check {receipt}."
            ) from None
    print(dest.read_text(), end="")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
