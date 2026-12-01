FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY minifreak_lab/__init__.py minifreak_lab/presets.py minifreak_lab/match_midi.py minifreak_lab/_preset_codec.py ./minifreak_lab/
ENTRYPOINT ["python"]
CMD ["-c", "from minifreak_lab.presets import read_preset; from minifreak_lab.match_midi import read_midi; print('MiniFreak preset and MIDI readers ready')"]
