# Music project import

## 2026-12-01 import

This section records the import and recovery instructions from before compaction.

### Source revisions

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

### Local recovery

The original Mac stores bundles and SHA-256 receipts at
`~/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf`. The `local.json`, `worktrees.json`,
and `remote.json` manifests list the corresponding source locations, heads, and full ref names.
`comparison.json` records byte comparisons of working changes against the chosen upstreams.
`archive-tags.json` maps the published history tags. Local snapshots keep eligible uncommitted
changes in patch files and copy eligible untracked source under `untracked/`.

The imported development trees used the captured upstream revisions as their base. Older MiniFreak
research and measured Mantra, Quad Cortex, and stem inputs were available in the local snapshot
and at the original runtime paths. The retired ToneDesk interfaces and previous Music Copy,
Rearrange, and MiniFreak trees remain accessible through their archived revisions.

Restore a historical source workspace from a verified bundle into a fresh directory. Verify and
apply `working.patch` there if applicable. Consult `snapshot.json` for its base and selected
untracked paths. Use the restored component's README to locate program state, external recordings,
model files, and frozen benchmark inputs. Installed launchers use their recorded source and
state paths on the Mac.

#### Local add-on archive

The portable local bundle preserves the original bytes and project-relative paths of 160
MiniFreak research files, three Mantra reference inputs, and four stem-analysis reference inputs.
Its independent Git branch contains `MANIFEST.sha256` for all 167 files. It is stored outside
this repository. External audio, models, plugin installations, and existing run state are
needed separately for a historical run.

```sh
(
  archive="$HOME/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf/local-addon" &&
  (cd "$archive" && shasum -a 256 -c music-lab-local-addon.bundle.sha256) &&
  restore_dir="$(mktemp -d)" &&
  git clone --branch local-recovery "$archive/music-lab-local-addon.bundle" "$restore_dir" &&
  (cd "$restore_dir" && shasum -a 256 -c MANIFEST.sha256 && git fsck --full --strict) &&
  printf 'Restored to %s\n' "$restore_dir"
)
```

Use the recovered `projects/` paths in an isolated workspace. The original archived run
directories identify each run's audio and frozen inputs.

### Consolidation boundaries

The two November 21 and 22 MiniFreak blind experiments each needed five identical source files
inside their own deployment. Their sandbox and sealed-input checks required independent copies.
The small November 19 and 20 launchers also used their resolved file locations to select the
correct experiment, including when launched through an external symlink.

The standalone Stem and Audio images had different build contexts. Each image's manifest reader
had to run with only the modules in that image. Studio and the standalone transcriber shared
the acoustic algorithms and MIDI writers through their package paths. Guitar training and
diagnostics preserved the evaluator fingerprints recorded in checkpoints.
On the original Mac, the reproducible scan and artifact comparisons are under
`~/Music/repository-backups/music-lab-20261201T044306Z-KsZiQf/verification/consolidation-closure/`.

## 2026-12-02 compaction

| Imported source | Current location |
| --- | --- |
| `rearrange`, `recording-timeline`, `audio-transcription`, `stem-analysis`, `score-analysis` | [`studio/`](../studio/README.md) |
| `minifreak-lab`, `mantra-vocal`, preset codec from `quad-cortex-tone` | [`tone/`](../tone/README.md) |
| Restored native Quad Cortex automation from `quad-cortex-tone` | [`tone/quad_cortex/`](../tone/quad_cortex/) |
| `local-learning`, `guitar-transcription-lab`, `rehearsal-review`, retired tools from `projects/tone` | Pre-compaction tag |

MiniFreak experiments, Neural DSP and stem research code, Quad Cortex device automation,
and score verification tools were removed. The compaction also removed ToneDesk and text-to-tone,
root shims, the paid OpenAI stages of Music Copy, standalone WAV cleanup, and Docker files.
PR #21 removed the Studio web app (HTTP server, `serve`, browser UI and Node tooling),
leaving the CLI and shared backend checks. Saved sessions were preserved.
Git tracks no files in `projects/`.

The native Quad Cortex helpers, recipes, and catalog were restored after compaction.
The archived artist preset study and ToneDesk remain retired. Native save uses vacancy and
selection evidence measured in Cortex Control 4.1.0 on 2026-12-02 and still needs a supervised
first save on the device.

The local asset consolidation moved the Studio model runtimes, vendor code and tools into
the Git-ignored [default Studio directories](../studio/docs/music-copy.md#runtime-and-assets).
Historical artifacts now use the following local archive locations:

| Artifact | Archive location |
| --- | --- |
| Rearrange runs and score outputs | `/Volumes/external/music/archive/rearrange/runs/` and `/Volumes/external/music/archive/rearrange/out/` |
| Music Copy Lab runs | `/Volumes/external/music/archive/music-copy-lab/runs/` |
| Earlier MiniFreak Lab checkout and outputs | `/Volumes/external/music/archive/minifreak-lab/` |
| Earlier component-local data | `/Volumes/external/music/archive/projects/<name>/local-data/` |

Keep saved identities and paths as historical evidence; check hashes and reconcile locations
before resuming. The archive relocation does not change the recording evidence.

GitHub has the source before these changes at `archive/music-lab/pre-compaction-20261201`
(`118f994`). Archived research results are at `~/Music/repository-backups/research-results-20261201`,
with a copy at `/Volumes/external/music-backups/research-results-20261201`. Comparison data is
at `~/Music/repository-backups/music-lab-baseline-20261201`. Some external audio has no second copy.

| PR | Merge title |
| --- | --- |
| #5 | Accept LAME end padding in stem MP3 verification |
| #6 | Remove score verification, root shims and rehearsal review |
| #7 | Remove retired experiment and research code |
| #8 | Remove ToneDesk, text-to-tone and device automation |
| #9 | Remove paid OpenAI stages from Music Copy |
| #10 | Make Neural DSP and Mantra preset saves safe |
| #11 | Fix stem separation locks, file collisions and cleanup |
| #12 | Fix Studio chord names and Gemini request safety |
| #13 | Merge MiniFreak, Mantra and preset tools into tone |
| #14 | Remove the remaining Docker setup |
| #15 | Merge Studio, timeline and transcription into studio |
| #16 | Merge stem separation and score analysis into studio |
| #17 | Update the Music Lab guides and agy advice |
| #18 | Fix MiniFreak reload checks and cutoff edits |
| #19 | Fix the Studio browser audio check and show missing model status |
| #20 | Overlap score page rasterization with PDF assembly |
| #21 | Remove the Studio web app |
| #22 | Add the band-live lineup profile |
| #23 | Add an opt-in Tsumugi bass source to Studio |

PR #17 updated the guides, agy advice, and archive recovery. PR #18 revised MiniFreak
reload verification and cutoff edits; matcher manifests now use v2 and old cache
entries are rendered again. PR #19 fixed the browser audio check and added missing
model status to source review before the web app was removed in #21. PR #20 overlapped
score page rasterization with PDF assembly. PR #22 added the five-player `band-live`
profile. PR #23 added opt-in Tsumugi bass transcription, using the existing Music Copy
worker without changing the default bass source.
