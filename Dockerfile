# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.1 AS uv
FROM python:3.12-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY --from=stem_analysis /pyproject.toml /stem/stem-analysis/pyproject.toml
COPY --from=stem_analysis /stem_analysis.py /stem/stem-analysis/stem_analysis.py
COPY --from=stem_analysis /stem_separation /stem/stem-analysis/stem_separation
RUN uv venv /opt/venv && \
    uv export --locked --no-dev --no-emit-package stem-analysis --no-hashes -o /tmp/runtime.txt && \
    uv pip sync --python /opt/venv/bin/python /tmp/runtime.txt && \
    uv pip install --python /opt/venv/bin/python --no-deps /stem/stem-analysis

FROM python:3.12-slim-bookworm
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 fonts-dejavu-core && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 10001 studio && useradd --uid 10001 --gid studio --no-create-home studio && \
    install -d -o studio -g studio /data
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY acoustic ./acoustic
COPY arrangement ./arrangement
COPY musiccopy ./musiccopy
COPY rearrange_studio ./rearrange_studio
COPY scripts ./scripts
COPY profiles ./profiles
COPY examples ./examples
COPY web ./web
COPY *.py config.json ./
USER studio
EXPOSE 8765
CMD ["python", "-m", "studio", "serve", "--host", "0.0.0.0", "--data", "/data"]
