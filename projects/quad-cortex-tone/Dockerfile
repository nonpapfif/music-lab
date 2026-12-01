FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY neural_preset.py qc_catalog.py _qc_catalog.py qc_recipes.py qc-setup.json tone_common.py ./
COPY reference/qc-devices.json reference/kick-back-presets.json ./reference/
ENTRYPOINT ["python"]
CMD ["-c", "from qc_catalog import load_catalog; print(len(load_catalog()), 'catalog entries')"]
