# Factory preset audit on 2026-11-09

MiniFreak V 4.0.2.6369 loaded and verified all 397 factory presets from the installed library.
The audit backed up 397 factory presets, 72 tutorials, and the index XML. All 470 backup
files matched the installed source hashes. The tutorial files were outside the engine audit.

| Bank | Engine checks passed |
| --- | ---: |
| Factory | 257 |
| MiniFreak 2.0 | 64 |
| MiniFreak 3.0 | 64 |
| MiniFreak 4.0 | 12 |

The audit compared 51,610 values across 130 mapped host parameters per preset, within
0.000002. Another 121 host parameters were recorded as unmapped. The 16,277 enum
checks compare the interpretation before and after plugin migration. They are an engine
consistency check.

Standalone MiniFreak V agreed with 36 oscillator, filter, and FX fields across Nioukoto,
First Contact, Twisted Minds, and 00s Vocoder. Four Nioukoto tooltips also matched the
normalized values rounded on a 0–100 display scale. Physical units, listening quality, and
hardware transfer were outside these checks.

```sh
uv run python -m minifreak_lab.audit --out outputs/factory-audit-2026-11-09
uv run python -m minifreak_lab.audit --resume outputs/factory-audit-2026-11-09
```

Use `--resume` only for the same interrupted audit. Each preset runs in a separate process after
a native crash was observed during repeated loads in one process. The output includes local
originals, catalog metadata, analysis, state files, and summary hashes. The command reproduces
the backup and engine checks. Standalone UI comparison is a separate manual step.
