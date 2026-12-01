# Restore the paused project

The user paused the project on November 1, 2026. Inspection and restoration do not require
starting training. Keep the saved STOP markers until an explicit request to resume.

## 1. Recover source and the private release

Use an account with access to `nonpapfif/guitar-transcription-lab`.
The original location avoids historical absolute-path references in older reports.

```bash
git clone https://github.com/nonpapfif/guitar-transcription-lab.git \
  /Users/elsholtzia/Music/GuitarTranscriptionLab
cd /Users/elsholtzia/Music/GuitarTranscriptionLab
git switch --detach pause-2026-11-01-v2
mkdir -p .cache/pause-download
gh release download pause-2026-11-01-v2 \
  --repo nonpapfif/guitar-transcription-lab \
  --dir .cache/pause-download
(cd .cache/pause-download && shasum -a 256 -c SHA256SUMS)
```

The release contains `research-state.tar.gz` and `SHA256SUMS`. The expected archive hash
and size also live in [archive-manifest.json](archive-manifest.json). GitHub supplies source
archives for the tagged commit. Do not replace a checksum failure with an unchecked copy.

## 2. Recreate the environment

The verified original runtime was Python 3.12.15 on macOS arm64, with Apple MPS. The shared
Python installation was not part of local removal. If missing, install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then use its
[Python installer](https://docs.astral.sh/uv/guides/install-python/).

```bash
uv python install 3.12.15
uv venv --python 3.12.15 .venv
uv pip sync --python .venv/bin/python requirements.lock
uv pip check --python .venv/bin/python
```

All package versions are pinned in `requirements.lock` and downloadable from
[PyPI](https://pypi.org/). System FFmpeg/FFprobe remain external tools. If absent, use the
[official downloads](https://ffmpeg.org/download.html) or the
[Homebrew formula](https://formulae.brew.sh/formula/ffmpeg). The archived environment
snapshot records actual package/tool versions. Package availability can change; the lock
is not a mirror of package wheels. No Hugging Face token or paid API is needed.

## 3. Download public source data before extracting saved metadata

These commands recreate only the selected samples, rather than full dataset archives.
Run them on a fresh checkout before extracting the research archive: preparation treats
an existing saved manifest as a complete dataset and will reject missing files.

```bash
.venv/bin/python scripts/fetch_public_samples.py \
  --output data/public/pilot-2026-10-31
.venv/bin/python -m scripts.prepare_research_data
.venv/bin/python -m scripts.prepare_note_data
```

| Source | Required archives or members | Existing tool |
| --- | --- | --- |
| [Guitar-TECHS](https://zenodo.org/records/14963133) | `P1_singlenotes.zip`, `P1_chords.zip`, `P2_singlenotes.zip`, `P3_music.zip`; selected DI/amp/MIDI only | `fetch_public_samples`, `prepare_research_data` |
| [EGFxSet](https://zenodo.org/records/7044411) | `Clean.zip`, `RAT.zip`, `Digital-Delay.zip`; Bridge open strings 1-6 only | `fetch_public_samples` |
| [GuitarSet 1.1.0](https://zenodo.org/records/3371780) | `annotation.zip`, `audio_mono-pickup_mix.zip`; selected 30 recordings | `prepare_note_data` |

All three stored releases declare CC-BY-4.0. Preserve creator attribution and source terms.
Exact archive URLs, selected ZIP members, checksums and file sizes are in
[download-sources.json](download-sources.json). Historical Zenodo metadata is included in
the private archive. The tools verify selected-member CRC/local SHA-256, not the complete
published ZIP checksum. The 62 excluded source audio/MIDI files occupy about 480.1 MB of
logical lengths. Prepared metadata, note banks and the 30 exact prepared GuitarSet WAVs
are restored from the research archive.

## 4. Restore the exact saved state

```bash
tar -xzf .cache/pause-download/research-state.tar.gz
```

This restores `runs/`, `models/`, selected `data/` metadata and `archive/`. It deliberately
overwrites regenerated manifests with the original versions, preserving the source/data/
config fingerprint. Original timestamps in those manifests are part of that fingerprint.
The `archive/launchagents/` files are reference copies. Do not install them directly.

The original prepared WAVs must also overwrite regenerated copies. Floating-point WAV
PEAK chunks contain creation timestamps: sample-identical regeneration changes the file
SHA-256. Keeping the original 30 prepared waveforms preserves the saved data hashes without
changing fingerprint rules. Do not regenerate those files after extracting the archive.

Verify all preserved files and downloaded or rebuilt data against the saved inventory:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
import json

inventory = json.loads(Path("archive/inventory.json").read_text())
for entry in inventory["files"] + inventory["all_data_files"]:
    path = Path(entry["path"])
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != entry["sha256"] or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Restored file mismatch: {path}")
print("All preserved and public-data hashes match")
PY
```

The v3 checkpoint requires fingerprint
`bf9712bd0b2198d16cc5c328c071382e0e2257b7333e9d25db642962fdca78d0`.
Verify it without starting a worker:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from scripts.note_research import identity

state = torch.load("models/note-noise-v3/latest.pt", map_location="cpu", weights_only=True)
actual = identity(Path("config/note-noise-research.json"))
if actual != state["fingerprint"]:
    raise ValueError("Source/data/config identity differs from the saved checkpoint")
print({key: state[key] for key in ("trial", "step", "total_steps", "fingerprint")})
PY
```

Expected counters are trial 182, step 2,775 and total 548,775. The saved source before pause
is `archive/v3-source-before-pause.tar` at commit `f5863b4c4d96b9c617d21f4d367a2f200921eb7c`.
The pause commit only changes documentation/instructions, so the fingerprint remains equal.
For older v2 runs, use their separately preserved source, not the v3 source. Do not remove
fingerprint guards or silently load an old checkpoint into changed code.

## 5. Inspect before resuming

```bash
.venv/bin/python -m scripts.note_negative_service status
.venv/bin/pytest -q
.venv/bin/ruff check scripts tests
.venv/bin/ruff format --check scripts tests
.venv/bin/mypy scripts tests
```

Status should show a stopped run and an unloaded service. Historical PID numbers may
have been reused by the operating system; the service-loaded state and real process
command are the authoritative checks. Restored logs are historical observations.

Only after the user explicitly requests training, recreate the agent with:

```bash
.venv/bin/python -m scripts.note_negative_service start
.venv/bin/python -m scripts.note_negative_service status
```

The controller writes current paths and clears the STOP marker. It resumes the saved
partial trial, then continues fixed paired-seed replications indefinitely. This is not
autonomous architecture development. Stop with `scripts.note_negative_service stop`.

For new research, create a branch from current `origin/master`, preserve the archived
baseline and use new run/model directories whenever the experiment identity changes.
