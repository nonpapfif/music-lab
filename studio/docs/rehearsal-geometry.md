# Rehearsal geometry and explicit edits

An exported guitar or bass TAB without any pitched string assignments now includes a
warning in MusicXML, the PDF page headers, the rehearsal cues, and the arrangement review.
The staff of a dual-role musician can still contain keyboard or alternate-string notes.
The primary TAB retains only bars performed on that primary instrument. An empty projected
TAB is not evidence of an absent guitar recording.

Review the saved source and roster before changing allocation. A dedicated guitar
variant can reserve the dual-role player for selected roles using the existing profile
format (remove keyboard alternates and select the desired guitar roles).
`research.rehearsal_edits.dedicated_guitar_profile` makes that explicit change on a
copy. Render the entire arrangement, including all parts and guide audio, using the
new profile. Do not replace a single part independently of the guide.

For a Group A-style rehearsal folder with musician-named parts:

```sh
cd studio
uv run --no-sync python -m research.rehearsal_geometry /path/to/rehearsal
```

The existing external Group A checker delegates to this command. Its
`MCOPY_PACKAGE_REPO` override selects a development checkout before integration;
otherwise it uses the installed Music Lab source (or an explicit Python path).

The string geometry fields retain the previous onset-based screen. The keyboard
`groups_over_6_pitched_notes` count now includes notes held from earlier attacks in
either staff. The original onset-only count is available as
`groups_over_6_onset_pitches`. The width and level-3 two-hand checks use the same
sounding notes. These are static screens at every written onset, not proof of
physical playability or of a MiniFreak assignment. Generated ties are split at
bar boundaries; the screen counts unique pitches and treats releases as
half-open intervals.

To correct a documented section name without changing the music clock, use
`research.rehearsal_edits.corrected_sections` with the old label, exact start and
end bar and prepared seconds, the replacement name, and the evidence citation.
It retains the model evidence and the original label in the correction record.
Pass the edited section list to the usual arrangement renderer so that score,
TAB and rehearsal cues are consistent. Labels remain candidates if listening
and exact boundaries are unverified.

The external Group B publisher selects the sections from an explicitly supplied
`--variant` source manifest or the CLI's embedded review source. Unspecified
end bars and prepared start seconds remain unknown. Without an override it
continues to use the agent's refined-section receipt. Use `python -m research.rehearsal_operational_checks`
with the historical package root, new package root, saved previous Group B
script, and a fresh output directory to verify both installed entry points
against the known reproductions and the no-override control. Repeat
`--variant-fixture /path/to/variant` to include saved compatibility reproductions.

The third QA publication uses a single new index instead of combining links from
historical catalogs. The selected delivery list is
[`package-qa-fixes-3/PACKAGES.md`](/Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-3/PACKAGES.md).
From `studio/`:

```sh
.venv/bin/python -m research.package_qa_round3 \
  /Volumes/external/music/experiments/accuracy-20261203 \
  /Volumes/external/music/experiments/accuracy-20261203/package-qa-fixes-3
```

Use a fresh output folder when replaying this command. It selects the newest complete
song delivery, republishes affected variants and writes `PACKAGES.md` and per-package
receipts. Earlier catalogs and producer runs remain historical and read-only.
The Lion delivery selects the saved matched PR 80 repeat-unfolded clock; the
publication check rejects a uniform source, mismatched individual score parts, or
MIDI timing from a different clock. The old Sleepwalk synth supplement is also
re-exported if its empty TAB lacks warnings, even with identical allocation.
KICK BACK's undecided preceding chorus-like sections have neutral rehearsal labels;
the documented first chorus entry remains at bar 46. The correction retains
the earlier raw label and timing evidence.
