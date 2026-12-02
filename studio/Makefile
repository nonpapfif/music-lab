.PHONY: check

check:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync mypy .
	uv run --no-sync pytest -q tests checks/test_stem_transcription.py
