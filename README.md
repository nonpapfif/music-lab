# Music Copy Lab

The redesign target is a playable song arrangement for five performers: guitar, keyboard, bass,
drums, and vocals. A request to analyse a song should produce five part scores, assignments for
additional recording layers, and section-specific instrumental and vocal sound/effect guidance.

See the [requirements baseline](docs/requirements.md), [proposed architecture](docs/architecture.md),
and [domain glossary](GLOSSARY.md).
This is the agreed product direction. The complete workflow has not been implemented yet.

## Existing runtime

The current tools support recording analysis, selected local stem extraction, MVSep API batches,
and experimental transcription. The older separation-first default and six-person band references
describe the legacy workflow rather than the redesigned product.

- Reuse verified results, run local separation, and use API fallback only for missing targets
  within the authorised scope.
- Select targets from an evidenced instrument map. Treat drums as one performance part.
- Run orchestration and API batches in `.venv`; local SW, public viperx vocal, and Mega 53
  models share `environments/msst`.
- Preserve selected FLAC and MP3 outputs. Remove WAV files only after full FLAC sample validation.
  The stem-delivery ZIP contract is MP3-only.
- Separate technical validation from musical review. Unreviewed audio remains `not_reviewed`.

Use `music-copy-orchestrator` or `music-stem-extraction` in chat for the existing workflow.
Standalone skill originals live in the canonical iCloud directory, linked through `.agents/skills`.
Keep source audio, models, environments, and results inside this project. Credentials belong in
`~/.config/secrets`.

`run_mvsep.command` launches the current Universe/KICK BACK plan, which reuses 12 existing results.
Other recordings need their own source, instrument map, extraction plan, and work directory.
The current runtime still has the seven open issues listed in the requirements baseline.

[Local execution contract](docs/mvsep-local-first.md) |
[API batch contract](docs/mvsep-workflow.md) |
[Instrument map](docs/instrument-map.md) |
[Workflow states and resume](docs/workflow-contract.md)
