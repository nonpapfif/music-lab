# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY mantra_presets.py ./
COPY --from=qc_src /neural_preset.py ./
ENTRYPOINT ["python"]
CMD ["-c", "from mantra_presets import build_mantra; print('Mantra preset codec ready')"]
