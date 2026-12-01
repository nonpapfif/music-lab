FROM python:3.12-slim-bookworm AS source
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY --from=arrangement_src /acoustic /rearrange/acoustic
COPY recording_timeline ./recording_timeline

FROM source AS test
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked
COPY tests ./tests
ENTRYPOINT ["python", "-m", "pytest", "-q"]

FROM source AS runtime
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev
ENTRYPOINT ["python", "-m", "recording_timeline"]
