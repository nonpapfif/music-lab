# Score analysis migration inventory

The PDF CLI comes from the canonical `music-pdf-analysis` skill at
`/Users/elsholtzia/Library/Mobile Documents/com~apple~CloudDocs/Codex/Skills/music-pdf-analysis`.
Its `references/score-semantics.md` and `references/artifact-contract.md` describe the
source-comparison and review fields. The project owns local invocation and the installed
homr adapter. The original skill still holds its original invocation and procedures.

The previous local run root is `/Users/elsholtzia/Music/score-analysis`. Historical outputs
stay there with their existing paths and hashes. Their reports distinguish source review,
notation corrections, XML analysis, rendering, and listening. Ignored local data links in
the original checkout point to the archived evidence on this host.

| Local relative path under the previous run root | Evidence |
| --- | --- |
| `audit-20261104/` | Audit findings, generated scores, and the first comparison and restart checks. |
| `fix-validation-20261104/` | Post-fix checks and Universe crop, XML, corrections, MIDI and review evidence. The source crop used in the new homr smoke test is `sample/source-crop.png`. |
| `runs/universe-487502/`, `runs/universe-487502-omr-pilot/`, `runs/universe-487502-comparison/` | PDF preparation, OMR sample and note comparisons against independent evidence. |
| `runs/universe-part-split/`, `runs/universe-separated-omr/`, `runs/universe-full-score-omr/` | Part PDFs, raw and corrected recognition, and review records. |
| `runs/universe-midi-delivery/`, `runs/universe-score-session-midi/` | Prior MIDI packages and their scope. |
| `runs/kickback-rearrange-comparison-20261118/`, `runs/kickback-rearrange-revision-20261118/` | Score-to-arrangement comparison and revision evidence. |
| `runs/kickback-minifreak-bridge-20261122/` | Original and later two-hand arrangement materials and review. |
| `studio/tests/fixtures/*.musicxml` in this checkout | Small generated MusicXML fixtures copied from `audit-20261104/code`. |

## Local runtime and recovery

Studio's `pdf` extra locks pdfplumber 0.11.11 and music21 10.5.2.
The original PDF check used bundled Python with pdfplumber 0.11.9. The original MusicXML
runtime is `/Users/elsholtzia/Music/rearrange/.venv/bin/python` with music21 10.5.2. The checked
recognition runtime is `/Users/elsholtzia/Music/rearrange/environments/score-omr/bin/python`
with homr 0.7.0, RapidOCR 3.10.0, and existing ONNX weights. On this host homr selected
CoreML for segmentation and CPU for the transformer. The models are in the existing
environment's site-packages. Keep the environment and model variants together for recovery.

Several archived manifests record source PDFs under their old absolute paths. Check the
recorded PDF hash before replacing those paths. The first Universe PDF path recorded in the
preparation manifest is currently missing. The split Horns I PDF and the archived crop were
available and used for testing. Source and review hashes refer to their original artifacts.
