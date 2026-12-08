# Kenshi Yonezu — Kanden

Recording: official-mv · [source](https://www.youtube.com/watch?v=UFQEttrn6CQ)

- Source ID: `kanden-official-mv-UFQEttrn6CQ`
- Audio: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`
- Audio SHA-256: `f2c9252c674290144ee3f43652dd0fd0fa8abbef370ee494a9f5fe0a690e1a9f`
- Retained source interval: 0–292.71 s.

## Existing findings

Imported from the prior instrument map. Confidence below follows that map. See the cited evidence for each claim. Human listening was not verified for this import.

- **vocals** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **drums** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **bass** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **guitar** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **wind** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://drumsmagazine.jp/news/20200706-yonedukenshi-kanden/)
- **strings** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://www.fove.tokyo/single-post/straysheep)
- **harp** (confirmed). Track-specific recording participation; audible regions not reviewed. [Evidence](https://www.fove.tokyo/single-post/straysheep)

## Prior evidence

- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/source.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/analysis.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/instrument-map.json`
- `/Volumes/external/music/archive/music-copy-lab/runs/kanden/analysis.json`

## Open questions

- Exact audible regions and separation quality not reviewed.
- MV boundaries unverified; full original timeline retained.
- Piano and additional percussion are unconfirmed candidates.

## Vocal FX measurement candidates (2026-12-03)

- Stem: `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/local/KANDEN/bs-roformer-sw-fixed-installed/vocals.flac` (SHA-256 `fb8c1cb7f40477a7dc9a17261ee7ca003d316f0ed84fe59fa18c6d6d9fb0a5f6`).
- Matched recording source: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`; source manifest `/Volumes/external/music/archive/music-copy-lab/runs/kanden-penthouse-fresh-20261020/KANDEN/source.json`.
- Analyst: Codex, local 16 kHz stereo measurements and corrected schema-3 calibration (SHA-256 `11f8dc3db08d547f10294314140b879834a5d14d58b25749f67affe01053b44b`). Prior candidates are archived; this revision uses validated AU EQ labels and joint harmony mode/interval evidence.
- These are provisional recreation settings, not identified original FX or replacements for prior rehearsal presets.
- Times below start at the first sample of the retained recording.
- Two 16-second windows selected by highest stem RMS in each half; section labels are not listening-verified.

| Prepared time (s) | Signal measurements | Mantra starting candidate | Evidence |
| --- | --- | --- | --- |
| 72.0–88.0 | Side/mid -11.6 dB; best coherent lag 86 ms (prominence 0.013) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-1.xml) |
| 242.0–258.0 | Side/mid -11.3 dB; best coherent lag 74 ms (prominence 0.012) | No positive model decision; dry comparison candidate only | [JSON](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.json) · [Preset](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/revision-2/songs/kenshi-yonezu-kanden/official-mv/energy-window-2.xml) |

- Confidence: low on original-song FX attribution; [corrected controlled-render report](/Volumes/external/music/experiments/accuracy-20261203/vocal-fx/REPORT.md) documents separated-domain misses, exact harmony ambiguity and weak correction controls. A lag is not a confirmed echo; no positive decision is not evidence of absence.
- Reviewer: automated exact field read-back through `build_mantra` on the legacy template and all 21 candidate dictionaries on a current 1.2.1 template. Real-song AU playback and human listening remain pending.

## Rehearsal package candidates (2026-12-05)

- Source: `/Volumes/external/music/archive/music-copy-lab/runs/kanden/input.flac`; SHA-256 `f2c9252c674290144ee3f43652dd0fd0fa8abbef370ee494a9f5fe0a690e1a9f`.
- Source interval: 0.0–292.7107709750567 s (original-input seconds).
- Analyst: Music Lab tools; Codex evidence review. Method: fresh default studio separation, model-assisted band-live arrangement and local tone candidate stages at commit `c72a5764a8c5b6728a95ed444ce169bb2bdc0add`. No paid API or hardware.
- Confidence: uncalibrated machine candidates; reviewer pending; human listening not verified; song agent exit 2.
- Package: [rehearsal](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kanden/rehearsal); [evidence](/Volumes/external/music/experiments/accuracy-20261203/rehearsal-packages/kenshi-yonezu-kanden/rehearsal/evidence.md).
- Stage results: arrangement=complete; dsp=complete; guitar_fx=complete; guitar_tone=complete; harmony=complete; key=complete; notes=complete; recording=complete; refined_sections=complete; sections=complete; separation=complete; synth_tone=unconfirmed; vocal_fx=complete.
- Open questions: source musical boundaries, beat and chord labels, separated instrument presence/bleed, pitch and fingering accuracy, live switching and tone fit. See the package checklist.

## Improvisation practice map candidate (2026-12-08)

- Chord source: purchased band score PDF (SHA-256 `5500bb665268c6ccb2ce28b409b7fba4dcb87717e07312947df823a9ce5954b9`), user-supplied, kept outside Git. Page renders and readings: `/Volumes/external/music/improv/kenshi-yonezu-kanden/`.
- Reading: Claude Sonnet (Claude Code subagent) read pages 2-17 (66 printed measures, 18 marked doubtful); a parallel Claude Haiku reading stopped after 14 measures and was not used. Both reported a 4-sharp key signature; Claude Opus 5.5 checked a crop and found 5 sharps (G# minor). Tempo mark: quarter = 103.
- Chart: `chart.json` (SHA-256 `6cad1243f3a77a59f8216ccc1e1dc64ae6fb2df2de563ceb0726dc4fbd2d9b91`), unfolded by Claude Opus 5.5 to 113 performed bars (verse repeat m6-m40, E/F section repeats). Unresolved: the form spans about 263.5 s against 292.7 s of audio; m13 "2x(F#7(#9))" meaning.
- Alignment: candidate anchors only (bar 1 at 0.247 s, 103 BPM), from the machine first downbeat and the drum fill on beat 4 at about 2.0 s. Not tapped or listened to.
- Map: `map-v1/map.json` (SHA-256 `7565a598ff33f7671410df11d6e9dfca15d1b6aaff93be9354e51595e8b5493b`) and `map-v1/backing.flac` (all stems except guitar, SHA-256 `200e37bdd72e92f9e543f3c4d86d37df894b5156e43f410930308cb131a46cd9`), built by `python -m improv build` from base commit `ff5953d` plus uncommitted improv changes.
- Theory engine review: Claude Fable read-only review; its ten findings were fixed with tests. Detours are rule-based suggestions, not listening-verified.
- Confidence: chords medium (single model reading, key corrected); timing low. Reviewer: pending. Human listening: not verified.
