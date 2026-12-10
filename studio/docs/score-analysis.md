# PDF score analysis

Restore notation from a PDF and record which passages have been compared with the source.
Status is on demand. See the [score glossary](../GLOSSARY.md#pdf-score-analysis).

## Execute

Run from `studio/` with Python 3.11 or later and the locked `pdf` extra.
For OMR, use the separate `environments/score-omr/bin/python` interpreter with homr 0.7.0
and existing OMR and OCR weights. Set `--homr-python` to its absolute path. From another
worktree or checkout, run `export MCOPY_ASSETS_ROOT="$HOME/Projects/music/music-lab/studio"` so the example
below selects the main checkout's OMR interpreter. The original smoke test used Apple Silicon
and Python 3.12.
Use a fresh output path for each step.

```sh
uv sync --locked --python 3.12 --extra pdf
uv run --locked --extra pdf python -m score_pdf prepare /path/to/score.pdf \
  --output runs/example/prepared
uv run --locked --extra pdf python -m score_pdf crop /path/to/score.pdf --page 1 --box 30 90 540 240 \
  --output runs/example/crop.png
uv run --locked --extra pdf python -m score_pdf omr runs/example/crop.png \
  --output runs/example/recognition \
  --homr-python "${MCOPY_ASSETS_ROOT:-$PWD}/environments/score-omr/bin/python"
uv run --locked --extra pdf python -m score_pdf analyze runs/example/recognition/crop.musicxml \
  --output runs/example/raw-analysis --midi
```

This setup retains the development packages for `make check`. A runtime-only sync
with `--no-dev` and without `--extra pdf` removes development and PDF packages from
the same environment. Use a different `UV_PROJECT_ENVIRONMENT` for a separate runtime.

Choose a crop around the intended staff and include its clef, key and time signatures where
possible. Coordinates are PDF points from the upper left. The OMR command keeps a local copy
of the crop and checks its recorded hash when a source sidecar is present. It uses the installed
models. A missing required weight surfaces in `homr.log`. `--tempo` adds an explicit playback
mark to the OMR XML when its value is known.

## Entry points

`score_pdf.py` carries the established PDF preparation, crop, and MusicXML analysis commands.
`homr_offline.py` runs the pinned local OMR interface in the selected Python environment.
With Studio installed in the PDF environment, `python -m score_pdf` also works from another
directory. Pass absolute input and output paths to share the same artifacts across directories.

## Part strips

```sh
uv run --locked --extra pdf python -m score_pdf parts /path/to/band-score.pdf --output runs/score/parts
```

Each system is found from the vertical line that starts it. Staves are grouped by the nearest
instrument label at the left margin. Text labels are read directly. @ELISE path labels are read
with a small glyph table taken from its fonts, and unread glyphs become `?`. Parts are matched
across systems by their position in the most common layout. Systems with another layout, such as
appendix pages, are skipped and listed in the manifest.

The default output has one PDF per guitar and bass, `Guitars` when there are two or more
guitars, `Keys` for all keyboard staves (`Key.n`, `Pf.`), and `Drums` for drums and percussion.
`--part` replaces the default. It takes a label (`E.G.1`), a preset (`Guitars`, `Keys`, `Drums`),
or labels joined with `+` (`Gt. II+Ba.`). `--title` defaults to the PDF stem. The output
directory must not exist.

Each page stacks the chord row (key, chords, rehearsal marks) above the selected staves for every
system on A4 pages. The output is vector, and objects of other staves are removed from the file.
The manifest records the source hash, the layout labels, each part's labels, file, hash, system
and page counts, skipped pages and systems, and `"review_status": "not_reviewed"`.

Checked layouts are @ELISE band scores (Kanden, KICK BACK) and a Yamaha band score (Universe).
The strips are a draft until a person checks them against the source PDF.

## Results and review

Preparation produces page previews, positioned geometry and text, and `manifest.json`.
Reports record the absolute source paths.
A crop includes a `.source.json` file with its source PDF hash, coordinates, and the PNG hash.
Keep the sidecar beside the exported PNG for OMR. Keep the OMR manifest and log with the raw
XML. The OMR output directory also keeps the crop, the incoming sidecar when supplied, and the
hash of raw `crop.musicxml`. Analyze the raw XML and any corrected XML in separate output
directories. `xml-analysis.json` reports parsed measures and review issues. `draft.mid` is optional.

A restoration review connects page, part and measure references to the exact artifact hash and
records corrections, observed errors, and render and listening status. MIDI delivery also
requires checking playback order across repeats and jumps. Preserve source PDFs, raw OMR
outputs, sidecars, and prior review reports when retrying. See the
[local source and recovery inventory](score-migration-inventory.md).

## Verify

```sh
uv run --locked python -m unittest discover -s tests -p test_score_pdf.py
uv run --locked --extra pdf python -m score_pdf analyze tests/fixtures/repeat.musicxml \
  --output runs/repeat-example --midi
```

The fixture command produces an analysis JSON and a draft MIDI with an unverified playback
order. The migrated prepare, crop and analyze outputs were compared with the previous CLI.
Extracted text, geometry, decoded preview and crop pixels, and draft MIDI matched across macOS
and Linux arm64 for a sample part PDF and MusicXML. A macOS homr smoke test
produced five recognized measures that remain marked for source review.
