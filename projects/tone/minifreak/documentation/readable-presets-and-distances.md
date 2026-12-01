# Editable presets and parameter distances

Generate a local library from an Arturia audit. The audit and the converted library contain
installed preset data and belong under the ignored `outputs/` tree.

```sh
uv run python -m minifreak_lab.exchange convert \
  --audit outputs/factory-audit-2026-11-09 \
  --out outputs/readable-library-2026-11-09
```

Each JSON document references a template and parameter definitions by relative path and SHA-256.
Copy the JSON alongside the original, change its `name`, and edit the settings. Preserve the
references when moving the copy. The build writes a native preset, an importable `.mnfx`
archive, a VST host state, and a reload report.

```sh
uv run python -m minifreak_lab.exchange build path/to/edited-preset.json --out outputs/my-tone
```

The observed `.mnfx` structure is a stored ZIP with an internal preset at
`MiniFreak/User/<bank>/<name>`. MiniFreak V 4.0.2.6369 accepted the stored archive in the
sample import. It rejected the tested deflate archive.

## Explore settings

```sh
uv run python -m minifreak_lab.space build \
  outputs/readable-library-2026-11-09 --out outputs/preset-map-2026-11-09 --clusters 8
uv run python -m minifreak_lab.space compare \
  outputs/preset-map-2026-11-09 Nioukoto 'First Contact' --out outputs/my-comparison.json
```

The factory map contains 397 presets, 78,606 distinct pairs, and 1,557 feature dimensions.
`--include-tutorials` expands it to 469 presets. The feature model uses separate coordinates
for categories and model-dependent knobs. It excludes disabled FX settings, centers modulation
depths, and distributes equal total weight over 13 parameter regions. Per-feature contributions
refer to squared distance. The eight PAM medoids provide exploratory groups.

Open the generated `index.html` locally. Inspect `distances.csv`, `neighbors.json`,
`clusters.json`, and `model.json` for the underlying analysis. Wave content, sequence steps,
macro paths, and other conditional behavior can change the sound independently of this model.

## Verified on 2026-11-09

- All 469 unchanged JSON documents reconstructed their templates byte for byte.
- All 469 generated archive members matched their templates.
- Two edited examples passed engine reload checks. One numeric example was also imported
  into standalone MiniFreak V and checked for Cutoff 25 and Attack 10.
- Ruff, mypy, and 15 tests passed at this checkpoint.

The standalone import sample covers one edit. Perceptual distance and hardware transfer
remain open validation tasks.
