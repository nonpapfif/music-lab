.PHONY: check browser-check

check:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync mypy .
	uv run --no-sync pytest -q
	npm run lint
	npm run typecheck
	npm run check:build
	npm test

browser-check:
	uv run --no-sync python -m checks.browser_studio $(BROWSER_ARGS)
