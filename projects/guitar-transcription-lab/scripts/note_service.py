from __future__ import annotations

from scripts import launchd_service
from scripts.note_research import RUN
from scripts.prepare_note_data import DATA
from scripts.research_service import service_definition

LABEL = "com.elsholtzia.guitar-transcription.note-v2"

_SERVICE = launchd_service.NoteService(
    RUN,
    DATA,
    LABEL,
    "scripts.note_research",
    "note-noise-v3",
    "v2",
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
    launchd_service.main("Control the local performed-note experiment", start, stop, status)
