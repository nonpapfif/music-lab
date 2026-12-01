FROM python:3.12-slim-bookworm AS source
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock stem_analysis.py ./
COPY stem_separation ./stem_separation
ENTRYPOINT ["python", "-m", "stem_analysis"]

FROM source AS test
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked
COPY tests ./tests
ENTRYPOINT ["python", "-m", "pytest", "-q"]

FROM source AS demucs
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --extra demucs
ENV TORCH_HOME=/models/torch

FROM source AS runtime
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev
