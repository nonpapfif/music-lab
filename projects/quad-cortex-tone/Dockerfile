FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY neural_preset.py ./
ENTRYPOINT ["python"]
CMD ["-c", "import neural_preset; print('Neural DSP preset codec ready')"]
