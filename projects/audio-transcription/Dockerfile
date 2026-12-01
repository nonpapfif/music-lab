FROM python:3.12-slim-bookworm AS source
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install --yes --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -r requirements.txt
COPY audio_transcription.py stem_transcription.py ./
COPY --from=arrangement_src /acoustic /rearrange/acoustic
COPY acoustic ./acoustic

FROM source AS test
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install pytest librosa
COPY --from=arrangement_src /tests /rearrange/tests
COPY --from=arrangement_src /musiccopy /rearrange/musiccopy
COPY checks ./checks
COPY musiccopy ./musiccopy
COPY tests ./tests
ENTRYPOINT ["python", "-m", "pytest", "-q", "tests", "checks"]

FROM source AS runtime
ENTRYPOINT ["python", "-m", "audio_transcription"]
