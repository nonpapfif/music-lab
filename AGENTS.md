# Project instructions

- Apply `$project-standards`.
- Keep the recording-timeline and stem bundle v1 contracts compatible.
- Keep local model assets, runs, and API credentials outside Git. The MSST worker uses its own interpreter.
- Check changes with `uv run --locked ruff check .`, `uv run --locked ruff format --check .`,
  `uv run --locked mypy .`, and `uv run --locked pytest -q`.
