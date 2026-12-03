"""Render isolated MiniFreak pitch stress cases with fixed, disjoint performances."""

import argparse
import json
import struct
from pathlib import Path
from typing import Any

from minifreak_lab._file_hash import sha
from minifreak_lab.match_render import MiniFreakRenderer, RenderConfig, write_raw_wav


def midi(path: Path, split: str, mono: bool) -> None:
    """One tick per millisecond; independent tune/test note sequences."""
    pitches = (48, 60, 67, 64, 71, 53, 55) if split == "tune" else (57, 69, 74, 62, 65, 77, 50)
    notes = [(0.35 + i * 0.57, 0.45 if not mono else 0.62, p) for i, p in enumerate(pitches)]
    if not mono:
        notes += [(4.6, 0.9, p) for p in ((60, 64, 67) if split == "tune" else (55, 59, 62))]
        notes += [(5.7, 0.8, p) for p in ((53, 65) if split == "tune" else (58, 70))]
    events = [(round(1000 * t), bytes((0x90, p, 91))) for t, _, p in notes]
    events += [(round(1000 * (t + d)), bytes((0x80, p, 0))) for t, d, p in notes]
    events.sort()

    def vlq(value: int) -> bytes:
        groups = [value & 127]
        while value > 127:
            value >>= 7
            groups.append(128 | (value & 127))
        return bytes(groups[::-1])

    track = b"\x00\xff\x51\x03\x07\xa1\x20"
    previous = 0
    for tick, message in events:
        track += vlq(tick - previous) + message
        previous = tick
    track += b"\x00\xff\x2f\x00"
    path.write_bytes(
        b"MThd"
        + struct.pack(">IHHH", 6, 0, 1, 500)
        + b"MTrk"
        + struct.pack(">I", len(track))
        + track
    )


def render(root: Path, source: Path, *, verified_voicing: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=False)
    renderer = MiniFreakRenderer(config=RenderConfig(tail_seconds=0.8))
    cases: list[dict[str, Any]] = []
    splits = (("test", 1),) if verified_voicing else (("tune", 0), ("test", 1))
    for split, i in splits:
        for kind, edits in (
            (
                "unison",
                {"Gen_UnisonMode": 0.5, "Gen_UnisonOn": 1.0, "Gen_UnisonSpread": 0.20 + 0.22 * i},
            ),
            ("sub", {"Osc2_CoarseTune": 0.375, "Osc2_Volume": 0.48 + 0.3 * i}),
            (
                "filter",
                {"Vcf_Cutoff": 0.27 + 0.12 * i, "Vcf_EnvAmount": 0.8, "Env_Decay": 0.35 + 0.16 * i},
            ),
            (
                "glide",
                {
                    "Osc_Glide": 0.30 + 0.15 * i,
                    "Osc_GlideMode": 0.2,
                    "Gen_UnisonOn": 1.0,
                    "Gen_UnisonMode": 0.0,
                },
            ),
        ):
            if verified_voicing:
                # Gen_UnisonOn is a deprecated field; explicitly set the
                # current voice allocation mode as well as the unison mode.
                if kind == "unison":
                    edits.update(
                        Gen_NoteMode=1 / 3,
                        Gen_UnisonMode=0.5,
                        Gen_UnisonCount=1.0,
                        Gen_UnisonSpread=0.22,
                    )
                elif kind == "glide":
                    edits.update(
                        Gen_NoteMode=0.0, Gen_LegatoMode=1.0, Gen_UnisonOn=0.0, Osc_GlideMode=0.2
                    )
                else:
                    continue
            name = f"{split}-{kind}"
            path = root / name
            path.mkdir()
            midi_path = path / "performance.mid"
            midi(midi_path, split, kind == "glide")
            row: dict[str, Any] = {
                "id": name,
                "kind": kind,
                "split": split,
                "midi": str(midi_path),
                "midi_sha256": sha(midi_path),
                "source": str(source),
                "source_sha256": sha(source),
                "edits": edits,
                "plugin": renderer.plugin_identity,
            }
            try:
                result = renderer.render_candidate(source, midi_path, edits=edits)
                wav = path / "render.wav"
                write_raw_wav(wav, result.audio, result.sample_rate)
                preset = path / "render.vstpreset"
                preset.write_bytes(result.preset_state)
                row.update(
                    audio=str(wav),
                    wav_sha256=sha(wav),
                    preset_sha256=sha(preset),
                    readback={k: result.raw_readback[k] for k in edits},
                )
            except (ValueError, RuntimeError, OSError) as exc:
                row["error"] = str(exc)
            cases.append(row)
            print(name, row.get("error", "ok"), flush=True)
    (root / "manifest.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--verified-voicing", action="store_true")
    args = parser.parse_args()
    render(args.output, args.source, verified_voicing=args.verified_voicing)
