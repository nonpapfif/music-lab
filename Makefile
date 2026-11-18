.PHONY: check browser-check

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy .
	uv run --locked pytest -q
	npm run lint
	npm run typecheck
	npm run build
	npm test
	git diff --exit-code -- web/*.js

browser-check:
	uv run --locked python -m checks.browser_studio $(BROWSER_ARGS)
