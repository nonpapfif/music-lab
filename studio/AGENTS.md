# Project instructions

- Apply `$project-standards`.
- Run `make check` after syncing the Python and frontend dependencies.
- Preserve recording identity, source time offsets, and the v1 prepared-audio clock.
- Preserve timeline and layer identities, prepared sample times, and review labels.
- Keep `inspect-stems` usable on Python 3.11 or later with the standard library.
- Keep recording-timeline and stem bundle v1 contracts compatible. Keep `inspect-timeline`
  and `inspect-layer-map` usable with Python 3.11 or later and the standard library.
- Keep reference media, generated bundles, checkpoints, and runs outside Git.
- Keep local model assets and API credentials outside Git. Use the separate MSST interpreter.
- For a model or pilot change, read the [transcription migration inventory](docs/transcription-migration-inventory.md)
  for the original worker, runtime, and evidence path.
- `make check` runs `pytest -q tests checks/test_stem_transcription.py`, `ruff check .`,
  `ruff format --check .`, `mypy .`, and the frontend checks.
  Run `uv run --locked python -m unittest discover -s tests -p test_audio_transcription.py`
  for the original inspect-stems unit tests.
- For PDF analysis, preserve input hashes, page and measure scope, and draft or review status.
  Keep raw recognition and corrected MusicXML in separate run directories.
- Run `uv run --locked python -m unittest discover -s tests -p test_score_pdf.py` for the
  original score analysis unit tests. When changing OMR, run a local crop using the separate
  homr interpreter and existing weights, then inspect raw XML analysis and artifact hashes.
  See the [score migration inventory](docs/score-migration-inventory.md) for runtime recovery.

- Keep this project's code, environments, models, run state and audio under this directory.
- Keep API key files in ~/.config/secrets, outside the project. Use environment variable names as filenames.
- Store user-authored skills in ~/Library/Mobile Documents/com~apple~CloudDocs/Codex/Skills.
- Link project .agents/skills entries to those canonical iCloud skill folders.
- Do not relocate bundled system skills or plugin-managed skills.
- Keep skill references self-contained so symlinks do not break relative paths.
- Never place API keys, .secrets, audio files or model weights inside skill folders.
- Explain results in concise, casual Korean.

## GitHub change workflow

- For each change, create a new branch from the up-to-date `origin/master`.
  Do not edit or commit directly on `master`.
- Commit only the task's source, configuration and documentation changes.
  Preserve `.gitignore`; never force-add secrets, audio, models, environments or run artifacts.
- Push the branch to `origin` and create a GitHub pull request targeting `master`.
- Run applicable checks and merge the pull request into `master` after required checks and reviews pass.
  The user has authorized routine commits, pushes, pull requests and merges in this workflow.
  Do not request the same approval again. Respect branch protection and do not bypass required reviews.
- After merging, return to `master`, update it with a fast-forward pull and verify the merged result.
