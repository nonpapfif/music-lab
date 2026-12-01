# Project instructions

- Apply `$project-standards`.
- Preserve input hashes, page and measure scope, and draft or review status.
- Keep raw recognition and corrected MusicXML outputs in separate run directories.
- Use existing local weights for OMR. For runtime setup or recovery, read
  [the migration inventory](docs/migration-inventory.md).
- Run `python -m unittest discover -s tests`. When changing the OMR route, also run one local
  crop through homr and inspect the raw XML analysis and its artifact hashes.
