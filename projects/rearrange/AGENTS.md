# Project instructions

- Apply `$project-standards`.
- Run `make check` after syncing the Python and frontend dependencies.

- Keep this project's code, environments, models, run state and audio under this directory.
- Keep API key files in ~/.config/secrets, outside the project. Use environment variable names as filenames.
- Store user-authored skills in ~/Library/Mobile Documents/com~apple~CloudDocs/Codex/Skills.
- Link project .agents/skills entries to those canonical iCloud skill folders.
- Do not relocate bundled system skills or plugin-managed skills.
- Keep skill references self-contained so symlinks do not break relative paths.
- Never place API keys, .secrets, audio files or model weights inside skill folders.
- Explain results in concise, casual Korean.

## GitHub change workflow

- For each change, create a new branch from the up-to-date `origin/master`.
  Do not edit or commit directly on `master`.
- Commit only the task's source, configuration and documentation changes.
  Preserve `.gitignore`; never force-add secrets, audio, models, environments or run artifacts.
- Push the branch to `origin` and create a GitHub pull request targeting `master`.
- Run applicable checks and merge the pull request into `master` after required checks and reviews pass.
  The user has authorized routine commits, pushes, pull requests and merges in this workflow.
  Do not request the same approval again. Respect branch protection and do not bypass required reviews.
- After merging, return to `master`, update it with a fast-forward pull and verify the merged result.
