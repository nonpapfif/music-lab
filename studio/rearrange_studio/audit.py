"""Append-only local event log shared by the CLI and session service."""

import json
import os
import re
import threading
from datetime import UTC, datetime
from pathlib import Path


def safe_message(exc: BaseException) -> str:
    message = str(exc)
    # OSError knows its exact file names. Mask their complete quoted forms in one pass before the
    # general patterns, including names from a wrapped cause such as an argparse.FileType error.
    quoted: dict[str, str] = {}
    error: BaseException | None = exc
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        for name in (getattr(error, "filename", None), getattr(error, "filename2", None)):
            if isinstance(name, os.PathLike):
                name = os.fspath(name)
            if isinstance(name, str) and name:
                for form in (repr(name), f"'{name}'", f'"{name}"'):
                    quoted[form] = f"{form[0]}[path]{form[0]}"
        error = error.__cause__ or error.__context__
    if quoted:
        pattern = "|".join(re.escape(form) for form in sorted(quoted, key=len, reverse=True))
        message = re.sub(pattern, lambda match: quoted[match[0]], message)
    message = re.sub(
        # A quoted path ends at the first matching quote followed by a delimiter, so a trailing
        # backslash in an unescaped message cannot swallow the rest of the message.
        r"(['\"])(?=(?:[A-Za-z]:)?[/\\])[^\r\n]*?\1(?=[\s:;,.!?)\]}]|$)",
        r"\1[path]\1",
        message,
    )
    message = re.sub(
        r"(?:[A-Za-z]:)?[/\\][^\s'\"]+",
        lambda match: "[path]" + match[0][len(match[0].rstrip(".,;:!?)]}")) :],
        message,
    )
    return " ".join(message.split())[:400] or type(exc).__name__


class AuditLog:
    def __init__(self, root: Path):
        self.path = root / "audit.jsonl"
        self.lock = threading.Lock()

    def record(
        self,
        job: str,
        operation: str,
        status: str,
        *,
        revision: int = 0,
        backend: str | None = None,
        error: BaseException | None = None,
    ) -> None:
        cause = error.__cause__ or error.__context__ if error else None
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "job": job,
            "operation": operation,
            "status": status,
            "revision": revision,
            "backend": backend,
            "error_type": type(error).__name__ if error else None,
            "message": safe_message(error) if error else None,
            "cause": safe_message(cause) if cause else None,
        }
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")

    def events(self, job: str) -> list[dict[str, object]]:
        from collections import deque

        latest: deque[dict[str, object]] = deque(maxlen=100)
        if self.path.exists():
            with self.lock, self.path.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("job") == job:
                        latest.append(event)
        return list(latest)
