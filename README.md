# Rearrange

Turn a short reference passage into performer parts, a concert-pitch MusicXML score
and a multi-track MIDI practice guide. The example is an original eight-bar passage
called *Window Steps*. Its notes were entered by hand.

## Run locally

Use Python 3.9 or newer. All commands run from the repository root and use the
standard library.

```sh
python3 rearrange.py examples/passage.json examples/two-guitars.json out/two-guitars
python3 rearrange.py examples/passage.json examples/two-keys.json out/two-keys
python3 -m unittest discover -s tests -v
```

Each output directory contains:

- `score.musicxml` — one labeled staff per performer, in concert pitch.
- `guide.mid` — one track per performer, using General MIDI guitar or piano sounds.
- `review.json` — the source evidence, player profile and a decision for each phrase.

Running the command again overwrites these three output files.

## Read the example

The two-guitar lineup gives the opening melody to Guitar 1, the pulse to Guitar 2
and the harmony to Keys. In the two-keyboard lineup, Keys 1 plays the melody,
Guitar plays the pulse and Keys 2 plays the harmony. The second-bar harmony has
no reference notes. The score marks bar 2 once above the top staff and the review
records `missing_evidence`. In bar 4 the harmony has an explicit whole bar of rest.
Bars 5–8 return to the three-part texture and close on C.

## Working model

Each source phrase has an ID, bar number, role, minimum skill level, required flag
and four quarter-note cells in 4/4. A cell contains MIDI pitches from 12 to 127.
Multiple pitches sound together. An empty cell is a known rest. A null cell list
means that the entire phrase lacks evidence.

A profile sets each player's instrument, supported roles, skill level, pitch
range and simultaneous note limit. Skill levels run from 1 to 5. Use integer
tempos from 4 to 300 BPM and JSON booleans for the required flag. One performer can take one whole phrase per
bar. Assignment maximizes the number of required phrases covered first, then
total phrases covered. Input order provides deterministic tie resolution.

The review distinguishes an assigned phrase, an explicit source rest, missing
evidence, absence of a capable player and a capable player being busy. Unassigned
parts are silent in both exports. Missing evidence and omitted required phrases also appear above the first staff
at the affected bar. The MIDI guide contains sounding notes only. The guide preserves
the source pitches, timing and chords. The model does not assess guitar fingerings,
transcribe audio, identify effects or model instrument changes.


Keep private source files in `inputs/`, local models in `models/` and generated
arrangements in `out/` or `outputs/`. These directories, local environment files
and the project virtual environment are ignored by Git.
