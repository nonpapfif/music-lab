from scripts.note_research import run
from scripts.research_model import ROOT

RUN = ROOT / "runs/note-noise-v3"
MODELS = ROOT / "models/note-noise-v3"
CONFIG = ROOT / "config/note-noise-research.json"

if __name__ == "__main__":
    run(CONFIG, RUN, MODELS)
