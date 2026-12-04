"""Freeze and score the user-written eight-bar DI exercise without model-derived labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.optimize import linear_sum_assignment

TUNING = (64, 59, 55, 50, 45, 40)
STEP = 1 / 3
Record = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_tab(path: Path) -> tuple[list[Record], list[float]]:
    """Parse fret attacks, ties, bend targets and vibrato from the authored grid."""
    bars: list[list[list[str]]] = []
    for line in path.read_text().splitlines():
        if re.match(r"^[eBGDAE]\s+\|", line):
            halves = line.split("|")[1:3]
            if line.startswith("e"):
                bars.extend([[], []])
            for i, half in enumerate(halves):
                bars[-2 + i].append(half.split())
    if len(bars) != 8 or any(len(b) != 6 or any(len(s) != 8 for s in b) for b in bars):
        raise ValueError("Unexpected eight-bar grid")
    notes: list[Record] = []
    dead = []
    for bar, strings in enumerate(bars):
        for step in range(8):
            if any(s[step] == "x" for s in strings):
                dead.append((bar * 8 + step) * STEP)
            for i, row in enumerate(strings):
                token = row[step]
                if not token.isdecimal():
                    continue
                fret = int(token)
                end = step + 1
                if bar == 4:
                    # The arpeggio rings until the next attack on that string or bar 6.
                    end = next((k for k in range(end, 8) if row[k].isdecimal()), 8)
                else:
                    while end < 8 and row[end] not in (".", "x") and not row[end].isdecimal():
                        end += 1
                kinds = []
                if bar == 2 and step < 4:
                    kinds.append("palm_mute")
                if any(t.startswith("b") for t in row[step + 1 : end]):
                    kinds.append("bend")
                if "~" in row[step + 1 : end]:
                    kinds.append("vibrato")
                notes.append(
                    {
                        "bar": bar + 1,
                        "step": step,
                        "pitch": TUNING[i] + fret,
                        "string": i + 1,
                        "fret": fret,
                        "start": (bar * 8 + step) * STEP,
                        "end": (bar * 8 + end) * STEP,
                        "kinds": kinds,
                    }
                )
    return sorted(notes, key=lambda n: (n["start"], n["string"])), dead


def audio_clock(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """5-ms envelope and positive high-frequency RMS flux, independent of transcription."""
    samples, rate = sf.read(path)
    if samples.ndim != 1:
        raise ValueError("Expected mono source")
    hop = rate // 200
    high = signal.sosfilt(signal.butter(2, 900, fs=rate, btype="highpass", output="sos"), samples)
    count = len(samples) // hop
    energy = np.sqrt(np.mean(samples[: count * hop].reshape(count, hop) ** 2, axis=1))
    hi = np.sqrt(np.mean(high[: count * hop].reshape(count, hop) ** 2, axis=1))
    flux = np.diff(np.log(hi + 1e-5), prepend=np.log(1e-5))
    return samples, energy, flux, rate


def pitch_peaks(
    samples: np.ndarray, rate: int, start: float, duration: float = 0.15
) -> list[tuple[int, float]]:
    """FFT peaks at expected onset, for auditable pitch support (not a note detector)."""
    y = samples[max(0, round(start * rate)) : round((start + duration) * rate)]
    if not len(y):
        return []
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=65536))
    peaks = signal.find_peaks(mag)[0]
    peaks = peaks[(peaks * rate / 65536 >= 65) & (peaks * rate / 65536 <= 1500)]
    ranked = sorted(peaks, key=lambda p: mag[p], reverse=True)[:8]
    return [
        (round(69 + 12 * np.log2(p * rate / 65536 / 440)), round(float(mag[p]), 4)) for p in ranked
    ]


def inspect(path: Path, notes: list[Record], dead: list[float]) -> list[Record]:
    samples, energy, flux, rate = audio_clock(path)
    rows = []
    for t in sorted({n["start"] for n in notes} | set(dead)):
        left, right = max(0, round((t - 0.08) * 200)), round((t + 0.08) * 200) + 1
        k = left + int(np.argmax(flux[left:right]))
        s = k / 200
        expected = [n["pitch"] for n in notes if n["start"] == t]
        peaks = pitch_peaks(samples, rate, s + 0.015)
        rows.append(
            {
                "grid": t,
                "attack": s,
                "flux": round(float(flux[k]), 3),
                "rms": round(float(max(energy[k : k + 30])), 6),
                "expected": expected,
                "peaks": peaks,
            }
        )
    return rows


def pairs(
    reference: list[Record],
    estimated: list[Record],
    *,
    offset: bool = False,
    tab: bool = False,
    pitch: bool = True,
    tolerance: float = 0.05,
) -> list[tuple[int, int]]:
    if not reference or not estimated:
        return []
    cost = np.full((len(reference), len(estimated)), 1e6)
    for i, r in enumerate(reference):
        for j, e in enumerate(estimated):
            dt = abs(r["start"] - e["start"])
            if dt > tolerance or (pitch and abs(r["pitch"] - e["pitch"]) > 0.5):
                continue
            if offset and abs(r["end"] - e["end"]) > max(0.05, 0.2 * (r["end"] - r["start"])):
                continue
            if tab and (r["string"], r["fret"]) != (e.get("string"), e.get("fret")):
                continue
            cost[i, j] = dt
    a, b = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(a, b, strict=True) if cost[i, j] < 1e6]


def score(reference: list[Record], estimated: list[Record], tab: bool = False) -> Record:
    n, m = len(reference), len(estimated)
    exact = pairs(reference, estimated)
    onset = pairs(reference, estimated, pitch=False)
    off = pairs(reference, estimated, offset=True)

    def f1(k: int) -> float:
        return 2 * k / (n + m) if n + m else 0.0

    result = {
        "n": n,
        "m": m,
        "onset_pitch_tp": len(exact),
        "onset_pitch_f1": f1(len(exact)),
        "onset_offset_tp": len(off),
        "onset_offset_f1": f1(len(off)),
        "onset_only_tp": len(onset),
        "onset_only_f1": f1(len(onset)),
        "pitch_given_onset": len(exact) / len(onset) if onset else None,
    }
    if tab:
        good = sum(
            (reference[i]["string"], reference[i]["fret"])
            == (estimated[j].get("string"), estimated[j].get("fret"))
            for i, j in exact
        )
        result.update(
            tab_exact=good,
            tab_given_pitch_onset=good / len(exact) if exact else None,
            tab_f1=f1(len(pairs(reference, estimated, tab=True))),
        )
    return result


def latency(di: Path, reamp: Path) -> tuple[float, float]:
    """Max log-RMS envelope correlation, first 10 seconds, 5-ms grid."""
    _, a, _, _ = audio_clock(di)
    _, b, _, _ = audio_clock(reamp)
    a, b = np.log(a[:2000] + 1e-5), np.log(b[:2000] + 1e-5)
    shifts = range(-20, 31)
    scores = [float(np.corrcoef(a[20:-31], b[20 + d : len(a) - 31 + d])[0, 1]) for d in shifts]
    k = int(np.argmax(scores))
    return shifts[k] / 200, scores[k]


def aligned(notes: list[Record], rows: list[Record], correction: bool) -> list[Record]:
    attacks = {r["grid"]: r["attack"] for r in rows}
    labels = []
    for note in notes:
        n = dict(note)
        n["grid_start"] = note["start"]
        n["start"] = attacks[note["start"]]
        n["end"] = max(n["start"] + 0.01, attacks.get(note["end"], note["end"]))
        # Audio spectra across all five takes show these two systematic deviations.
        # The performed strings are not video-confirmed; preserve the original TAB
        # separately and exclude these cells from audio-supported fingering metrics.
        mismatch = note["bar"] == 1 or (note["bar"] == 2 and note["step"] == 4)
        if correction and mismatch:
            n["pitch"] = 63
        if note["bar"] == 6:
            mismatch = True
            if correction:
                n["pitch"] = {1: 71, 2: 66, 3: 62, 4: 55}[note["string"]]
        n["tab_disputed"] = mismatch
        labels.append(n)
    return labels


def make_backing(rate: int, length: int) -> np.ndarray:
    """Fixed synthetic bass/drums; intentionally not a real-song generalization test."""
    rng = np.random.default_rng(20261204)
    backing = np.zeros((length, 2))
    for beat in range(32):
        start = round(beat * 2 * STEP * rate)
        n = min(round(0.48 * rate), length - start)
        t = np.arange(n) / rate
        freq = (55, 65.406, 73.416, 49)[beat // 8]
        bass = (0.8 * np.sin(2 * np.pi * freq * t) + 0.2 * np.sin(4 * np.pi * freq * t)) * np.exp(
            -5 * t
        )
        drums = np.sin(2 * np.pi * (45 * t + 3 * (1 - np.exp(-30 * t)))) * np.exp(-24 * t)
        if beat % 2:
            drums = rng.normal(0, 0.4, n) * np.exp(-35 * t)
        backing[start : start + n] += np.column_stack((bass + 0.6 * drums, bass + 0.6 * drums))
    return backing


def freeze(tab: Path, di_dir: Path, qc: Path, out: Path) -> None:
    if (out / "di-tab-v1.json").exists():
        raise FileExistsError("Choose a new freeze directory")
    notes, dead = parse_tab(tab)
    paths = sorted(di_dir.glob("*.wav"))
    if len(paths) != 5:
        raise ValueError("Expected five DI takes")
    inspections = {p.stem: inspect(p, notes, dead) for p in paths}
    items: list[Record] = []
    for p in paths:
        rows = inspections[p.stem]
        items.append(
            {
                "id": p.stem.split()[0],
                "condition": "DI",
                "source": str(p),
                "source_sha256": digest(p),
                "latency": 0.0,
                "correlation": None,
                "intended": aligned(notes, rows, False),
                "reference": aligned(notes, rows, True),
            }
        )
    p1 = items[0]
    sets = sorted(qc.glob("out*/captures"))
    assert len(sets) == 3
    for captures in sets:
        condition = captures.parent.name.split("-2026")[0]
        files = sorted(captures.glob("*.wav"))
        assert len(files) == 36
        for p in files:
            delay, corr = latency(paths[0], p)
            item: Record = {
                "id": condition + "--" + p.stem,
                "condition": condition,
                "scene": p.stem,
                "source": str(p),
                "source_sha256": digest(p),
                "latency": delay,
                "correlation": corr,
            }
            for key in ("reference", "intended"):
                item[key] = [
                    dict(n, start=n["start"] + delay, end=n["end"] + delay) for n in p1[key]
                ]
            items.append(item)
    mix_dir = out / "mixes"
    mix_dir.mkdir()
    for item in list(items):
        if item["condition"] != "out3-balance":
            continue
        audio, rate = sf.read(item["source"])
        guitar = np.repeat(audio[:, None], 2, axis=1)
        backing = make_backing(rate, len(audio))
        backing *= np.sqrt(np.mean(guitar**2) / np.mean(backing**2))
        mix = guitar + backing
        gain = min(1.0, 0.9 / float(np.max(np.abs(mix))))
        path = mix_dir / (item["scene"] + ".wav")
        sf.write(path, gain * mix, rate, subtype="FLOAT")
        sf.write(path.with_name(path.stem + "-guitar.wav"), gain * guitar, rate, subtype="FLOAT")
        items.append(
            dict(
                item,
                id="mix--" + item["scene"],
                condition="mix",
                source=str(path),
                source_sha256=digest(path),
                guitar=str(path.with_name(path.stem + "-guitar.wav")),
            )
        )
    doc = qc / "bank7-final-master-6songs-out3-mono-2026-11-28.md"
    data = {
        "tab": str(tab),
        "tab_sha256": digest(tab),
        "preset": str(doc),
        "preset_sha256": digest(doc),
        "nominal": notes,
        "dead_grid": dead,
        "inspections": inspections,
        "items": items,
    }
    (out / "di-tab-v1.json").write_text(json.dumps(data, indent=2) + "\n")


def realized(source: Record, rows: list[Record]) -> list[Record]:
    from arrangement.percussion_parts import performed_bars
    from arrangement.score.clock import ScoreClock

    clock = ScoreClock.from_source(source, len(source["timeline"]))
    attacks: list[Record] = []
    active: dict[tuple[str, int], Record] = {}
    last_bar: dict[str, int] = {}
    for (player, bar), row in sorted(performed_bars(rows).items()):
        if row["instrument"] != "guitar":
            continue
        if last_bar.get(player) != bar - 1:
            active = {}
        last_bar[player] = bar
        t = source["timeline"][bar - 1]["start"]
        for step, dur in enumerate(clock.cell_lengths[bar - 1]):
            now = {}
            for pitch, (string, fret) in zip(
                row["cells"][step], row["technique"][step]["string_fret"], strict=True
            ):
                key = player, pitch
                if pitch in row["continuations"][step] and key in active:
                    n = active[key]
                    n["end"] = t + dur
                else:
                    n = {"pitch": pitch, "string": string, "fret": fret, "start": t, "end": t + dur}
                    attacks.append(n)
                now[key] = n
            active = now
            t += dur
    return attacks


def evaluate(item: Record, dest: Path, base: bool, root: Path) -> None:
    from xml.etree import ElementTree as ET

    from acoustic.analyzer import AudioAnalyzer
    from arrangement.allocation import arrange, parts
    from arrangement.score.notation import score_xml
    from arrangement.score.tablature import tab_xml

    path = Path(item["source"])
    if digest(path) != item["source_sha256"]:
        raise ValueError("Changed input")
    kwargs: Record = {}
    guitar = path
    if item["condition"] == "mix":
        rec = root / "prepared" / item["scene"] / "manifest.json"
        manifest = root / "separated" / item["scene"] / "manifest.json"
        if not manifest.is_file():
            return
        if json.loads(rec.read_text())["recording_id"] != item["source_sha256"]:
            raise ValueError("Prepared reference does not match frozen mixture")
        # Use the verified native bundle for the new provenance-sensitive policy.
        if not base:
            from acoustic.transcription_instruments import sw_guitar_stems
            from audio_transcription import inspect_stems

            bundle = inspect_stems(manifest, rec)
            guitar = Path(bundle["stem_paths"]["guitar"])
            kwargs["guitar_mix_provenance"] = {
                k: bundle[k] for k in ("model", "source_audio_sha256")
            }
            kwargs["guitar_mix_provenance"]["stems"] = {
                n: bundle["stems"][n] for n in sw_guitar_stems(bundle)
            }
            path = rec.parent / "audio.flac"
        else:
            from audio_transcription import inspect_stems

            bundle = inspect_stems(manifest, rec)
            guitar = Path(bundle["stem_paths"]["guitar"])
            path = rec.parent / "audio.flac"
    source = AudioAnalyzer().analyze(
        path,
        dest,
        bpm=90.0,
        first_downbeat=0.0,
        steps_per_beat=4,
        stems={"guitar": guitar},
        **kwargs,
    )
    raw = source["tracks"][0]["model_notes"]
    profile = json.loads((Path.cwd() / "profiles/band-live.json").read_text())
    rows = arrange(source, profile)
    tab = realized(source, rows)
    tracks = list(parts(source, profile, rows))
    marks: list[str | None] = []
    for player, bars in tracks:
        if player["instrument"] != "guitar":
            continue
        xml = tab_xml(
            score_xml(
                source["title"], source["tempo"], [(player, bars)], rows, source, part_only=True
            ),
            "guitar",
        )
        (dest / "guitar.tab.musicxml").write_bytes(xml)
        marks.extend(e.text for e in ET.fromstring(xml).iter("other-technical"))
    evidence = [m for p in source["phrases"] for m in p.get("guitar_technique_evidence", [])]
    pm = [m for m in evidence if m["kind"] == "palm_mute"]
    pm_ref = [n for n in item["reference"] if "palm_mute" in n["kinds"]]
    # Strict default cues are written only if they survive the actual TAB export.
    pm_written = marks.count("P.M.")
    pm_matches = len(pairs(pm_ref, pm))
    keep = [n for n in item["reference"] if not n["tab_disputed"]]
    delay = item["latency"]

    def valid_time(n: Record) -> bool:
        t = n["start"] - delay
        return 2.55 <= t < 3.8 or 5.22 <= t < 13.25 or 15.9 <= t

    result = {
        "id": item["id"],
        "condition": item["condition"],
        "raw": raw,
        "tablature": tab,
        "technique_evidence": evidence,
        "printed_marks": marks,
        "raw_corrected": score(item["reference"], raw),
        "raw_intended": score(item["intended"], raw),
        "tab_intended": score(item["intended"], tab, True),
        "tab_subset": score(keep, [n for n in tab if valid_time(n)], True),
        "pm": {
            "reference": len(pm_ref),
            "projected": len(pm),
            "written": pm_written,
            "matched_evidence": pm_matches,
        },
        "bend_reachable": len(pairs([n for n in item["reference"] if "bend" in n["kinds"]], raw)),
        "vibrato_reachable": len(
            pairs([n for n in item["reference"] if "vibrato" in n["kinds"]], raw)
        ),
        "backend": source["tracks"][0]["transcription_backend"],
        "mixed_policy": source["tracks"][0].get("guitar_from_mix", False),
    }
    (dest / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(item["id"], result["raw_corrected"], flush=True)


def written_notes(path: Path, source: Record) -> list[Record]:
    """Read actual written TAB attacks, pitches, string/fret, and tied durations."""
    from xml.etree import ElementTree as ET

    root = ET.parse(path)
    divisions = int(root.findtext("part/measure/attributes/divisions", "1"))
    notes: list[Record] = []
    active: dict[tuple[int, int], Record] = {}
    for measure, bar in zip(root.findall("part/measure"), source["timeline"], strict=False):
        cursor = bar["start"]
        previous_start = cursor
        for node in measure.findall("note"):
            duration = int(node.findtext("duration", "0")) / divisions * 60 / source["tempo"]
            if node.find("chord") is None:
                previous_start = cursor
                cursor += duration
            pitch = node.find("pitch")
            string = node.findtext("notations/technical/string")
            fret = node.findtext("notations/technical/fret")
            if pitch is None or string is None or fret is None:
                continue
            midi = (
                12 * (int(pitch.findtext("octave", "0")) + 1)
                + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[
                    pitch.findtext("step", "")
                ]
                + int(pitch.findtext("alter", "0"))
            )
            key = (midi, int(string))
            ties = {t.get("type") for t in node.findall("tie")}
            kinds = [m.text for m in node.findall("notations/technical/other-technical") if m.text]
            if "stop" in ties and key in active:
                event = active[key]
                event["end"] = previous_start + duration
                event["marks"].extend(kinds)
            else:
                event = {
                    "pitch": midi,
                    "string": int(string),
                    "fret": int(fret),
                    "start": previous_start,
                    "end": previous_start + duration,
                    "marks": kinds,
                }
                notes.append(event)
            if "start" in ties:
                active[key] = event
            else:
                active.pop(key, None)
    return notes


def rescore(root: Path, base: bool) -> None:
    data = json.loads((root / "di-tab-v1.json").read_text())
    run = root / ("base-runs" if base else "master-runs")
    output = root / ("base-written" if base else "master-written")
    output.mkdir(exist_ok=True)
    for item in data["items"]:
        path = run / item["id"]
        if not (path / "result.json").is_file():
            continue
        source = json.loads((path / "source.json").read_text())
        expected_mix = expected_guitar = item["source_sha256"]
        if item["condition"] == "mix":
            rec = json.loads((root / "prepared" / item["scene"] / "manifest.json").read_text())
            stem = json.loads((root / "separated" / item["scene"] / "manifest.json").read_text())
            if rec["recording_id"] != expected_mix:
                raise ValueError("Prepared source identity differs from frozen mixture")
            expected_mix = rec["audio"]["sha256"]
            expected_guitar = stem["stems"]["guitar"]["sha256"]
        if source["mix_sha256"] != expected_mix or source["tracks"][0]["sha256"] != expected_guitar:
            raise ValueError(f"Analysis receipt does not match frozen source: {item['id']}")
        result = json.loads((path / "result.json").read_text())
        notes = written_notes(path / "guitar.tab.musicxml", source)
        keep = [n for n in item["reference"] if not n["tab_disputed"]]

        def valid_time(n: Record, delay: float = item["latency"]) -> bool:
            t = n["start"] - delay
            return 2.55 <= t < 3.8 or 5.22 <= t < 13.25 or 15.9 <= t

        pm_ref = [n for n in item["reference"] if "palm_mute" in n["kinds"]]
        pm_pred = [n for n in notes if "P.M." in n["marks"]]
        # Also compare actual notation to the intended score grid, independently of expressive timing.
        grid_keep = [
            n
            for n in data["nominal"]
            if n["bar"] not in (1, 6) and not (n["bar"] == 2 and n["step"] == 4)
        ]
        reachability = {
            kind: {
                clock: {
                    str(tolerance): len(
                        pairs(
                            [n for n in item["reference"] if kind in n["kinds"]],
                            estimates,
                            tolerance=tolerance,
                        )
                    )
                    for tolerance in (0.05, 0.1)
                }
                for clock, estimates in (("raw", result["raw"]), ("written", notes))
            }
            for kind in ("bend", "vibrato", "palm_mute")
        }
        result.update(
            raw_supported_subset=score(keep, [n for n in result["raw"] if valid_time(n)]),
            reachability=reachability,
            written_notes=notes,
            written_tab_intended=score(item["intended"], notes, True),
            written_tab_subset=score(keep, [n for n in notes if valid_time(n)], True),
            written_grid_subset=score(grid_keep, [n for n in notes if valid_time(n)], True),
            written_pm=score(pm_ref, pm_pred),
            written_note_count=len(notes),
        )
        (output / (item["id"] + ".json")).write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    for name in ("tab", "di", "qc", "out"):
        f.add_argument(name, type=Path)
    e = sub.add_parser("evaluate")
    e.add_argument("root", type=Path)
    e.add_argument("--base", action="store_true")
    e.add_argument("--condition")
    e.add_argument("--item")
    r = sub.add_parser("rescore")
    r.add_argument("root", type=Path)
    r.add_argument("--base", action="store_true")
    a = parser.parse_args()
    if a.action == "rescore":
        rescore(a.root, a.base)
    elif a.action == "freeze":
        freeze(a.tab, a.di, a.qc, a.out)
    else:
        items = json.loads((a.root / "di-tab-v1.json").read_text())["items"]
        for item in items:
            if (a.condition and item["condition"] != a.condition) or (
                a.item and item["id"] != a.item
            ):
                continue
            dest = a.root / ("base-runs" if a.base else "master-runs") / item["id"]
            if not (dest / "result.json").exists():
                evaluate(item, dest, a.base, a.root)


if __name__ == "__main__":
    main()
