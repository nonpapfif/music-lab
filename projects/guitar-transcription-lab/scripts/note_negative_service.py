from __future__ import annotations

from scripts import launchd_service
from scripts.note_negative_research import RUN
from scripts.prepare_note_data import DATA
from scripts.research_service import service_definition

LABEL = "com.elsholtzia.guitar-transcription.note-noise-v3"

_SERVICE = launchd_service.NoteService(
    RUN,
    DATA,
    LABEL,
    "scripts.note_negative_research",
    "note-v2",
    "v3",
    service_definition,
)
TARGET = _SERVICE.target
PLIST = _SERVICE.plist
definition = _SERVICE.definition
loaded = _SERVICE.loaded
status = _SERVICE.status
start = _SERVICE.start
stop = _SERVICE.stop


if __name__ == "__main__":
    launchd_service.main("Control the matched-band negative experiment", start, stop, status)
