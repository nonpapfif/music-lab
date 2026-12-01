# Music project import

## Source revisions

These are the verified source defaults captured from the private upstream repositories.
In this repository, each upstream tip is an ancestor of the import. Its original branch and
other source branches are available through tags under `archive/<repository>/upstream/heads/`.
Original release tags are under `archive/<repository>/upstream/tags/`. Additional local branches,
checkout tips, and attached worktree commits carry `local/` or `worktrees/` tags.

| Upstream | Branch | Commit |
| --- | --- | --- |
| `audio-transcription` | `main` | `36f566c08070b6fd9f6575d082acee238a300a03` |
| `guitar-transcription-lab` | `master` | `7c446b4d9181727997c0c3d178e42f2e0444be76` |
| `local-learning` | `master` | `f25e6bdb12e3b2b154386eca7418a76bfd793555` |
| `mantra-vocal` | `main` | `4134ad180e0b9b0f6d3df65022f7e9d1a43a152b` |
| `minifreak-lab` | `master` | `e7d590d53fe3b1c35fc71a2a01b16d3ff9ce1ace` |
| `quad-cortex-tone` | `main` | `b78cf529a375646d3f76bbaf8bfb07e6af6ecbf6` |
| `rearrange` | `master` | `6b1193859d93b418946fbbcb96a96fc27878d5db` |
| `recording-timeline` | `main` | `ab9ee488ed3241819f9154165731a080f510665e` |
| `rehearsal-review` | `main` | `f8c2db7e2471786d8a6e3cf2c69d9dd5040f7a23` |
| `score-analysis` | `main` | `c6ffdeee321542d01fc1ed60a8b0506fe870a19e` |
| `stem-analysis` | `main` | `9f041a793d3ffad655669e56c21a9482a6b7b8d9` |
| `tone` | `master` | `24d967713996b6040aee2a9e1f2380c9c9f8d9f1` |

## Local recovery

The original Mac stores bundles and SHA-256 receipts at
`~/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf`. The `local.json`, `worktrees.json`,
and `remote.json` manifests list the corresponding source locations, heads, and full ref names.
`comparison.json` records byte comparisons of working changes against the chosen upstreams.
`archive-tags.json` maps the published history tags. Local snapshots keep eligible uncommitted
changes in patch files and copy eligible untracked source under `untracked/`.

The selected development trees use the captured upstream revisions as their base. Older MiniFreak
research and measured Mantra, Quad Cortex, and stem inputs remain available in the local snapshot
and at the original runtime paths. The retired ToneDesk interfaces and previous Music Copy,
Rearrange, and MiniFreak trees remain accessible through their archived revisions.

Restore a historical source workspace from a verified bundle into a fresh directory. Verify and
apply `working.patch` there if applicable. Consult `snapshot.json` for its base and selected
untracked paths. Use the owning component's README to locate program state, external recordings,
model files, and frozen benchmark inputs. Installed launchers use their recorded source and
state paths on the Mac.

### Local add-on archive

The portable local bundle preserves the original bytes and project-relative paths of 160
MiniFreak research files, three Mantra reference inputs, and four stem-analysis reference inputs.
Its independent Git branch contains `MANIFEST.sha256` for all 167 files. It is stored outside
this repository. External audio, models, plugin installations, and existing run state are
needed separately for a historical run.

```sh
archive="$HOME/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf/local-addon"
restore_dir="$(mktemp -d)"
(cd "$archive" && shasum -a 256 -c music-lab-local-addon.bundle.sha256)
git clone --branch local-recovery "$archive/music-lab-local-addon.bundle" "$restore_dir"
(cd "$restore_dir" && shasum -a 256 -c MANIFEST.sha256 && git fsck --full --strict)
```

Use the recovered `projects/` paths in an isolated workspace. The original archived run
directories identify each run's audio and frozen inputs.

## Consolidation boundaries

The two November 21 and 22 MiniFreak blind experiments each need five identical source files
inside their own deployment. Their sandbox and sealed-input checks require independent copies.
The small November 19 and 20 launchers also use their resolved file locations to select the
correct experiment, including when launched through an external symlink.

The standalone Stem and Audio images have different build contexts. Their manifest readers
must run with only the modules available in the respective image. Studio and the standalone
transcriber share the acoustic algorithms and MIDI writers through their existing package paths.
Guitar training and diagnostics preserve the evaluator fingerprints recorded in checkpoints.
On the original Mac, the reproducible scan and artifact comparisons are under
`~/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf/verification/consolidation-closure/`.
