# KICK BACK rehearsal tone guide

Times are relative to the supplied local recording. Use the generated cues to plan changes
between the vocal, guitar, and keyboard parts.

Tone request for this set: **$tone**

| Time | Section | Lead Mantra | Separate backing | QC guitar | MiniFreak V |
| --- | --- | --- | --- | --- | --- |
$cues

## Load the generated presets

- Copy the Mantra presets to a user bank in the installed Mantra preset directory.
- Import the QC plugin presets into the matching plugin bank in Cortex Control.
- Import the MNFX presets into MiniFreak V.

Use the backing column when a separate singer can cover the part. When the guitarist doubles
on keyboard, rehearse the instrument changes and assign overlaps to the dedicated keyboardist.

## Regenerate a set

Run the launcher from the tone checkout. The output defaults to `tone-desk/sets`.

```sh
./tone-desk/generate.command "KICK BACK"
```

Run `./tone-desk/generate.command --help` for the supported tone phrases. Choose one phrase
per part when supplying `--tone`.
