# Rehearsal geometry and explicit edits

An exported guitar or bass TAB without any pitched string assignments now includes a
warning in MusicXML, the PDF page headers, the rehearsal cues, and the arrangement review.
The staff of a dual-role musician can still contain keyboard notes. An empty projected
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
