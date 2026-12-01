# score-analysis

Restore notation from a PDF and record which passages have been compared with the source.
Status is on demand. [Glossary](GLOSSARY.md)

## Execute

Run from this checkout with Python 3.11 or later. OMR also uses an existing Python environment
with homr 0.7.0 and its local OMR and OCR weights. The smoke test used Apple Silicon and
Python 3.12. Use a fresh output path for each step.

```sh
python -m pip install -r requirements.txt
python -m score_pdf prepare /path/to/score.pdf --output runs/example/prepared
python -m score_pdf crop /path/to/score.pdf --page 1 --box 30 90 540 240 \
  --output runs/example/crop.png
python -m score_pdf omr runs/example/crop.png --output runs/example/recognition \
  --homr-python /path/to/homr-environment/bin/python
python -m score_pdf analyze runs/example/recognition/crop.musicxml \
  --output runs/example/raw-analysis --midi
```

Choose a crop around the intended staff and include its clef, key and time signatures where
possible. Coordinates are PDF points from the upper left. The OMR command keeps a local copy
of the crop and checks its recorded hash when a source sidecar is present. It uses the installed
models. A missing required weight surfaces in `homr.log`. `--tempo` adds an explicit playback
mark to the OMR XML when its value is known.

## Entry points

`score_pdf.py` carries the established PDF preparation, crop, and MusicXML analysis commands.
`homr_offline.py` runs the pinned local OMR interface in the selected Python environment.

## Results and review

Preparation produces page previews, positioned geometry and text, and `manifest.json`.
Reports record the source paths used on the Mac.
A crop includes a `.source.json` file with its source PDF hash, coordinates, and the PNG hash.
Keep the sidecar beside the exported PNG for OMR. Keep the OMR manifest and log with the raw
XML. The OMR output directory also keeps the crop, the incoming sidecar when supplied, and the
hash of raw `crop.musicxml`. Analyze the raw XML and any corrected XML in separate output
directories. `xml-analysis.json` reports parsed measures and review issues. `draft.mid` is optional.

A restoration review connects page, part and measure references to the exact artifact hash and
records corrections, observed errors, and render and listening status. MIDI delivery also
requires checking playback order across repeats and jumps. Preserve source PDFs, raw OMR
outputs, sidecars, and prior review reports when retrying. See the
[local source and recovery inventory](docs/migration-inventory.md).

## Verify

```sh
python -m unittest discover -s tests
python -m score_pdf analyze tests/fixtures/repeat.musicxml --output runs/repeat-example --midi
```

The fixture command produces an analysis JSON and a draft MIDI with an unverified playback
order. The migrated prepare, crop and analyze outputs were compared with the previous CLI.
Extracted text, geometry, decoded preview and crop pixels, and draft MIDI matched across macOS
and Linux arm64 for the Universe Horns I PDF and a sample MusicXML. A macOS homr smoke test
produced five recognized measures that remain marked for source review.
