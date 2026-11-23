# Project instructions

- Apply `$project-standards`.
- Keep `inspect-stems` usable on Python 3.11 or later with the standard library.
- Preserve recording, timeline and layer identities, prepared sample times, and review labels.
- Keep input bundles, checkpoints and runs outside version control.
- For a model or pilot change, read [the migration inventory](docs/migration-inventory.md) for the
  original worker, runtime and evidence path.
- Run `python -m unittest discover -s tests`. For transcription changes also run
  `python -m pytest -q checks` with the audio dependencies.
