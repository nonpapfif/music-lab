# Project instructions

- This project was paused by the user on November 1, 2026. Do not start training or install
  background agents without an explicit request to resume. Read docs/restart.md first.
- Explain findings, plans and work notes to the user in concise, casual Korean.
- Write every committed file entirely in English, including documentation and instructions.
- Write branch names, commit messages, PR titles/descriptions, and GitHub comments in English.
- Review complete staged text, not just new lines, for this language boundary.
- Use English for code, names, comments, docstrings and logs.
- The goal is transcription of effected guitar, including single notes and strummed chords.
- Record performed notes separately from effect-generated pitched content and repeats.
- Preserve continuous pitch for bends, slides and vibrato before semitone quantization.
- Do not infer a unique dry performance when the observed wet signal is ambiguous.
- Do not claim listening review, transcription accuracy or completed training without evidence.
- Keep model development independent from MusicCopyLab.
- Reference existing MusicCopyLab assets read-only; do not copy or modify them by default.
- Keep new data, environments, models and experiment outputs under this project.
- Keep secrets in ~/.config/secrets, outside the repository.
- Keep user-authored skills in the canonical iCloud Skills directory.
- Start with a small, labeled experiment; do not install or download unrelated assets.
- Split data by source performance before augmentation, windowing or reamping.
- Never use rejected model outputs or cover TABs as original-recording ground truth.
- Keep signal measurements, model estimates, human labels and listening judgments distinct.

## Local unattended research

- Run ongoing experiments as local Python jobs managed by launchd.
- Do not call LLMs or paid APIs from unattended workers or schedule Codex heartbeat turns.
- Read progress when the user asks; do not send recurring progress messages.
- Keep checkpoints, metrics and errors so progress can be checked without rerunning work.
- Continuous execution means the defined experiment loop, not autonomous source-code development.
- Report synthetic validation, source-provided labels and real-recording review separately.

## GitHub workflow

- Create each change branch from up-to-date origin/master.
- Commit only source, configuration and documentation.
- Never force-add secrets, datasets, audio, weights, environments or run artifacts.
- Push the branch and open a pull request targeting master.
- Run applicable checks and respect required reviews and branch protection.
- Merge after the required checks and reviews pass, then fast-forward local master.
- The user has authorized routine commits, pushes, pull requests and merges.
