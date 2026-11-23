# score-analysis

Restore notation from a PDF and record which passages have been compared with the source.
Status is on demand. [Glossary](GLOSSARY.md)

## Execute

Run from this checkout with Python 3.11 or later and `requirements.txt`. OMR also uses an
existing Python environment with homr 0.7.0 and its local OMR and OCR weights. The smoke test
used Apple Silicon and Python 3.12. Use a fresh output path for each step.

```sh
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

### Run PDF and MusicXML processing in Docker

Build from the checkout at `/Users/elsholtzia/Music/projects/score-analysis`.
Use a host directory with the source PDF and draft MusicXML. Bind it read-only and bind a
separate output directory for results. Source paths in container reports use the mount paths.

```sh
docker build -t score-analysis:local .
inputs=/absolute/path/to/score-inputs
outputs="$PWD/outputs/docker"
mkdir -p "$outputs"

score() {
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$inputs,dst=/inputs,readonly" \
    --mount "type=bind,src=$outputs,dst=/outputs" score-analysis:local "$@"
}
score prepare /inputs/score.pdf --output /outputs/prepared
score crop /inputs/score.pdf --page 1 --box 30 90 540 240 --output /outputs/crop.png
score analyze /inputs/draft.musicxml --output /outputs/analysis --midi
```

The image runs `prepare`, `crop`, and `analyze` with Python 3.12. For recognition, run the
host `omr` command on the exported PNG beside its `.source.json` file. Use the existing
homr environment and local weights above, then make the recognized MusicXML available to
the container through the input mount. Keep the OMR manifest and log with the raw XML.

## Entry points

`score_pdf.py` carries the established PDF preparation, crop, and MusicXML analysis commands.
`homr_offline.py` runs the pinned local OMR interface in the selected Python environment.

## Results and review

Preparation produces page previews, positioned geometry and text, and `manifest.json`.
A crop includes a `.source.json` file with its source PDF hash and coordinates. The OMR output
directory keeps the crop, the incoming sidecar when supplied, raw `crop.musicxml`, its hash,
and `homr.log`. Analyze the raw XML and any corrected XML in separate output directories.
`xml-analysis.json` reports parsed measures and review issues. `draft.mid` is optional.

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

Run the same unit suite inside the built image with the local fixtures mounted read-only.

```sh
docker run --rm --network none --entrypoint python \
  --mount "type=bind,src=$PWD/tests,dst=/app/tests,readonly" \
  score-analysis:local -m unittest discover -s tests
```

The fixture command produces an analysis JSON and a draft MIDI with an unverified playback
order. The migrated prepare, crop and analyze outputs were compared with the previous CLI.
On Linux arm64, extracted text, geometry, decoded preview and crop pixels, and draft MIDI
matched the host results for the Universe Horns I PDF and a sample MusicXML. Each crop's hash
matches its own PNG file. A container crop also passed through macOS homr and back to the
container for analysis. The five recognized measures remain marked for source review.


## Local learning and monitoring

Compare draft MusicXML from known pages and group related pages by score edition. Track corrections separately from the draft.
This on-demand CLI has no persistent job counter. The [music dashboard](http://127.0.0.1:3000/d/music-projects) shows the observation scope.
See the [local evaluation plan](</Users/elsholtzia/Projects/Project Index/Projects/music-local-learning.md>) for the acceptance criteria.
