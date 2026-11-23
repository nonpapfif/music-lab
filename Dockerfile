FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY score_pdf.py homr_offline.py ./

ENTRYPOINT ["python", "-m", "score_pdf"]
