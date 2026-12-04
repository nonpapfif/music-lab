"""Rehearsal package orchestration and stage-specific export errors."""

from contextlib import ExitStack
from pathlib import Path

from arrangement.domain import Record
from arrangement.percussion_parts import performed_bars
from arrangement.playability import source_family
from arrangement.score.clock import ScoreClock
from arrangement.score.live_effects import EffectCue, measured_cues
from arrangement.score.markings import ScoreMarkings, chord_chart
from arrangement.score.notation import PdfEngraver, Tracks, score_xml
from arrangement.score.playback import midi, write_guides
from arrangement.score.tablature import tab_pdf, tab_xml

__all__ = ["export", "midi", "score_xml"]

MACHINE_GUIDE_NOTICE = (
    "The delivered scores, guide audio, guide MIDI and practice tracks represent the machine "
    "allocation, not the proposed live arrangement. Follow machine cues when playing along; "
    "the proposed parts may have different entries or notes."
)


class ExportError(RuntimeError):
    def __init__(self, artifact: Path, cause: Exception):
        self.artifact = artifact
        super().__init__(f"Rehearsal export {artifact.name}: {cause}")


def cue_sheet(source: Record, decisions: list[Record], cues: list[EffectCue] | None = None) -> str:
    if cues is None:
        cues = measured_cues(decisions)
    by_part: dict[tuple[str, int], list[EffectCue]] = {}
    for cue in cues:
        by_part.setdefault((cue.player, cue.bar), []).append(cue)
    lines = [
        "# Rehearsal cues",
        "",
        "Effects are source evidence or estimates. Verify by ear.",
        MACHINE_GUIDE_NOTICE,
        "guide.wav and the practice tracks contain dry synthesized instruments.",
        (
            "guide-effects.wav auditions local live approximations of the optional cues. "
            "The original hardware presets are unknown."
            if any(c.device for c in cues)
            else "No effect audition was generated: no measured cue matches a declared capability."
        ),
        "",
    ]
    phrase_fermatas = {p["id"]: set(p.get("fermatas", [])) for p in source.get("phrases", [])}
    shared_fermatas: dict[int, set[int]] = {}
    if source.get("phrases"):
        count = max(len(source.get("timeline", [])), max(p["bar"] for p in source["phrases"]))
        marks = ScoreMarkings(source, ScoreClock.from_source(source, count))
        shared_fermatas = marks.fermatas
        for bar in sorted(
            marks.sections.keys()
            | marks.chords.keys()
            | marks.fermatas.keys()
            | marks.key_changes.keys()
        ):
            words = list(marks.sections.get(bar, []))
            key_text = marks.key_label(bar)
            if key_text:
                words.append(key_text)
            words.extend(
                f"step {c.step + 1}: {c.symbol}" + (" (estimate)" if c.estimated else "")
                for c in marks.chords.get(bar, [])
            )
            words.extend(f"step {i + 1}: fermata" for i in sorted(marks.fermatas.get(bar, [])))
            lines.append(f"- Bar {bar}: " + " / ".join(words))
    cover_rows = [r for r in decisions if r.get("cover_role")]
    if cover_rows:
        lines.extend(
            [
                "",
                "## Non-band source coverage",
                "",
                "Sound types are playable suggestions, not verified original presets.",
            ]
        )
        sections = sorted(source.get("sections", []), key=lambda s: s["start_bar"])
        by_cover: dict[tuple[str, str, str, str, str], list[int]] = {}
        for row in sorted(cover_rows, key=lambda r: r["bar"]):
            section = next(
                (s["name"] for s in reversed(sections) if s["start_bar"] <= row["bar"]), "Passage"
            )
            who = row["player"] or "Unassigned"
            instrument = row["instrument"] or "no playable capacity"
            sound = row.get("cover_sound", "omitted")
            key = (
                section,
                who,
                str(row["source_instrument"]),
                row["cover_role"],
                f"{instrument}: {sound}",
            )
            by_cover.setdefault(key, []).append(row["bar"])
        for (section, who, original, role, sound), bars in by_cover.items():
            spans: list[list[int]] = []
            for bar in sorted(set(bars)):
                if spans and bar == spans[-1][-1] + 1:
                    spans[-1].append(bar)
                else:
                    spans.append([bar])
            ranges = ", ".join(str(s[0]) if len(s) == 1 else f"{s[0]}–{s[-1]}" for s in spans)
            lines.append(f"- {section}, bars {ranges}: {who} — {original} ({role}) → {sound}.")
        lines.extend(["", "## Performance and effects", ""])
    previous: dict[str, str] = {}
    effects_in_use: dict[tuple[str, str], tuple[int, str]] = {}
    for row in decisions:
        if row["status"] != "assigned":
            if (
                row["status"] in {"no_capable_player", "player_busy"}
                and row.get("base_role") == "backing"
                and source_family(row.get("source_instrument")) == "vocals"
            ):
                lines.append(f"- Bar {row['bar']}: unassigned backing vocal. {row['reason']}")
            continue
        who, instrument = row["player"], row["instrument"]
        bar = row["bar"]
        if previous.get(who) != instrument:
            gear = f" ({row['equipment']})" if row.get("equipment") else ""
            lines.append(f"- Bar {bar}: {who} — play {instrument}{gear}.")
            previous[who] = instrument
        local = phrase_fermatas.get(row["phrase"], set()) - shared_fermatas.get(bar, set())
        for step in sorted(local):
            lines.append(f"- Bar {bar}: {who} — step {step + 1}: fermata.")
        fx = row.get("effects")
        if row.get("shared_cover") and not row.get("cover_performance"):
            if fx:
                lines.append(
                    f"- Bar {bar}: {who} — {row['source_instrument']} shares the current tone; "
                    "independent effects are not auditioned."
                )
            continue
        if row.get("shared_layers") and not row.get("layer_performance"):
            note = "; independent effects are not auditioned" if fx else ""
            lines.append(
                f"- Bar {bar}: {who} — {row['source_instrument']} is layered on the same "
                f"{instrument} staff and shares the current tone{note}."
            )
            continue
        if isinstance(fx, dict):
            for cue in by_part.get((who, bar), []):
                effect, value, unit, device = cue.effect, cue.value, cue.unit, cue.device
                if device:
                    earlier = effects_in_use.get((who, effect))
                    if earlier and (earlier[0] != bar - 1 or earlier[1] != device):
                        lines.append(
                            f"- After bar {earlier[0]}: {who} — bypass {effect} on {earlier[1]}."
                        )
                    action = "Set" if earlier == (bar - 1, device) else "Engage"
                    lines.append(
                        f"- Bar {bar}: {who} — optional live cue: {action} {effect} on "
                        f"{device}; try {value} {unit} and verify against the recording."
                    )
                    effects_in_use[who, effect] = (bar, device)
                else:
                    lines.append(
                        f"- Bar {bar}: {who} — possible {effect} ({value} {unit}). "
                        "Play the written attacks dry; this setup has no declared equivalent."
                    )
        elif fx:
            description = ", ".join(str(item) for item in fx)
            lines.append(f"- Bar {bar}: {who} — source cue: {description}.")
    for (who, effect), (last, device) in effects_in_use.items():
        lines.append(f"- After bar {last}: {who} — bypass {effect} on {device}.")
    if source.get("tracks"):
        lines.extend(["", "See source track evidence for modulation/reverb uncertainty."])
    return "\n".join(lines) + "\n"


def export(
    source: Record,
    tracks: Tracks,
    decisions: list[Record],
    output: Path,
    *,
    share_layers: bool = False,
) -> list[Record]:
    part_dir = output / "parts"
    part_dir.mkdir(exist_ok=True)
    target = output / "score.musicxml"
    try:
        with ExitStack() as resources:
            engraver = PdfEngraver(resources)
            scores = [(output / "score", tracks)]
            scores.extend((part_dir / f"P{i}", [track]) for i, track in enumerate(tracks, 1))
            clock = ScoreClock.from_source(source, len(tracks[0][1]))
            assignments = performed_bars(decisions)
            for prefix, selected in scores:
                target = prefix.with_suffix(".musicxml")
                xml = score_xml(
                    source["title"],
                    source["tempo"],
                    selected,
                    decisions,
                    source,
                    part_only=prefix.parent == part_dir,
                    share_layers=share_layers,
                )
                target.write_bytes(xml)
                target = prefix.with_suffix(".pdf")
                engraver.render(xml, target)
                player = selected[0][0]
                if prefix.parent == part_dir and player["instrument"] in {"guitar", "bass"}:
                    instrument_bars = {
                        bar
                        for (name, bar), row in assignments.items()
                        if name == player["id"] and row["instrument"] == player["instrument"]
                    }
                    target = prefix.with_suffix(".tab.musicxml")
                    target.write_bytes(
                        tab_xml(xml, player["instrument"], instrument_bars=instrument_bars)
                    )
                    target = prefix.with_suffix(".tab.pdf")
                    tab_pdf(source, player, decisions, clock, target, xml)
        target = output / "guide.mid"
        target.write_bytes(midi(source["tempo"], tracks, decisions, source))
        target = output / "guide.wav"
        cues = measured_cues(decisions)
        practice = write_guides(target, clock, tracks, decisions, cues)
        target = output / "cues.md"
        target.write_text(cue_sheet(source, decisions, cues))
        target = output / "chord-chart.md"
        target.write_text(chord_chart(source))
        return practice
    except Exception as exc:
        raise ExportError(target, exc) from exc
