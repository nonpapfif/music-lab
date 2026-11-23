"""Build preset-only Logic Pro 13 projects from a local two-track native template."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import plistlib
import shutil
import struct
import subprocess
import sys
import tempfile
import uuid
from xml.etree import ElementTree as ET

from pedalboard import load_plugin

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from worker import (  # noqa: E402
    COMPONENTS, PRESET_TAGS, au_state, compare_state, fields, hash_file, load,
    merge_state, preset_xml, set_state,
)

ALT = Path("Alternatives/000")
PROJECT_DATA = ALT / "ProjectData"
INFO = Path("Resources/ProjectInformation.plist")
META = ALT / "MetaData.plist"
TEMPLATE = Path(__file__).with_name("template.logicx")
NATIVE_AUDIO_STRIPS = 5
NATIVE_AUDIO_TRACKS = 2
FIRST_OBJECT = 88
FIRST_AUTOMATION = 24
ARRANGE = (23, 4)
AUTOMATION = (23, 8)
AUDIO_CHANNELS = (14, 36)
SETUP = {
    "Archetype Cory Wong X": (b"NCWX", 2),
    "Archetype John Mayer X": (b"NJMX", 1),
    "Archetype Nolly X": (b"NANX", 2),
    "Archetype Tim Henson X": (b"NTHX", 2),
}


def u16(data: bytes | bytearray, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def u32(data: bytes | bytearray, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def b16(value: int) -> bytes:
    return struct.pack("<H", value)


def b32(value: int) -> bytes:
    return struct.pack("<I", value)


def b64(value: int) -> bytes:
    return struct.pack("<Q", value)


@dataclass
class Chunk:
    header: bytearray
    payload: bytearray

    @property
    def kind(self) -> str:
        return self.header[:4][::-1].decode("ascii")

    @property
    def group(self) -> tuple[int, int]:
        return u32(self.header, 6), u32(self.header, 10)

    @property
    def channel(self) -> int:
        return u32(self.header, 14)

    @property
    def row(self) -> int:
        return u32(self.header, 18)

    def clone(self) -> Chunk:
        return Chunk(self.header.copy(), self.payload.copy())

    def pack(self) -> bytes:
        return bytes(self.header) + b64(len(self.payload)) + self.payload


def unpack_project(data: bytes) -> tuple[bytes, list[Chunk]]:
    if data[:4] != b"#G\xc0\xab" or struct.unpack_from("<Q", data, 16)[0] != len(data) - 24:
        raise ValueError("Invalid Logic project header")
    offset = 24
    chunks = []
    while offset < len(data):
        header = bytearray(data[offset : offset + 28])
        size = struct.unpack_from("<Q", data, offset + 28)[0]
        end = offset + 36 + size
        if end > len(data):
            raise ValueError("Truncated Logic project chunk")
        chunks.append(Chunk(header, bytearray(data[offset + 36 : end])))
        offset = end
    return data[:16], chunks


def pack_project(header: bytes, chunks: list[Chunk]) -> bytes:
    body = b"".join(chunk.pack() for chunk in chunks)
    return header + b64(len(body)) + body


def one(chunks: list[Chunk], kind: str, group: tuple[int, int], key: int | None = None) -> Chunk:
    matches = [
        chunk for chunk in chunks
        if chunk.kind == kind and chunk.group == group and (key is None or chunk.row == key)
    ]
    if len(matches) != 1:
        raise ValueError(f"Unexpected number of {kind} {group} {key} chunks")
    return matches[0]


def object_id(row: int) -> int:
    return FIRST_OBJECT + 4 * row


def automation_id(row: int) -> int:
    return FIRST_AUTOMATION + 4 * row


def identity(project: str, job_id: str, purpose: str) -> bytes:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"neural-logic/{project}/{job_id}/{purpose}").bytes


def c_string(text: str, width: int) -> bytes:
    safe = text.encode("utf-8")[: width - 1].decode("utf-8", "ignore").encode("utf-8")
    return safe.ljust(width, b"\0")


def long_name(name: str) -> bytes:
    raw = name.encode("utf-8")
    return b16(len(raw)) + raw + (b"\0" if len(raw) % 2 else b"")


def after_name(data: bytes | bytearray, offset: int) -> int:
    end = offset + 2 + u16(data, offset)
    return end + end % 2


def environment_name(data: bytes | bytearray) -> str:
    return data[160 : 160 + u16(data, 158)].decode("utf-8")


def track_name(job: dict[str, str]) -> str:
    return f"{job['artist']} - {job['name']}"


def source_element(job: dict[str, str]) -> ET.Element:
    path = Path(job["preset"])
    if hash_file(path) != job["preset_sha256"]:
        raise ValueError(f"Source preset changed since queue creation: {path}")
    root = load(path, PRESET_TAGS[job["plugin"]])
    models = [node for node in root.children if node.tag == "appModel"]
    if len(models) != 1:
        raise ValueError(f"Expected one appModel in {path}")
    return preset_xml(models[0])


def preset_envelope(plugin, default: dict, base: ET.Element, job: dict[str, str]) -> dict:
    source = source_element(job)
    applied = copy.deepcopy(base)
    merge_state(applied, source)
    set_state(plugin, default, applied)
    envelope, readback = au_state(plugin.raw_state)
    report = compare_state(fields(source), fields(readback), job["plugin"])
    if report["differences"]:
        raise ValueError(f"AU settings did not round-trip for {job['id']}: {report}")
    # Preserve the source properties even when the installed AU omits an obsolete default.
    xml = ET.tostring(applied, encoding="utf-8")
    envelope["jucePluginState"] = b"VC2!" + b32(len(xml)) + xml + b"\0"
    envelope["name"] = job["name"]
    return envelope


def isolated_envelope(job: dict[str, str]) -> dict:
    result = subprocess.run(
        [sys.executable, str(Path(__file__)), "--read-au-state"],
        input=json.dumps(job).encode(),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"AU host failed for {job['id']} ({result.returncode}): "
            f"{result.stderr.decode(errors='replace').strip()}"
        )
    return plistlib.loads(result.stdout)


def read_au_state() -> None:
    job = json.load(sys.stdin)
    plugin = load_plugin(str(COMPONENTS / f"{job['plugin']}.component"))
    default, base = au_state(plugin.raw_state)
    envelope = preset_envelope(plugin, default, base, job)
    sys.stdout.buffer.write(plistlib.dumps(envelope, fmt=plistlib.FMT_BINARY))


def make_env(seed: Chunk, row: int, count: int, name: str, guid: bytes) -> Chunk:
    chunk = seed.clone()
    data = chunk.payload
    chunk.header[10:14] = b32(object_id(row))
    data[16:20] = b32(object_id(row))
    data[45:47] = b16(count - row)
    data[82:84] = b16(9 + 66 * row)
    data[158 : after_name(data, 158)] = long_name(name)
    offset = after_name(data, 158)
    data[offset : offset + 2] = b16(row + 1)
    data[-16:] = guid
    return chunk


def make_strip(seed: Chunk, row: int, name: str, guid: bytes | None) -> Chunk:
    chunk = seed.clone()
    chunk.header[14:18] = b32(row)
    chunk.payload[6:8] = b16(row)
    chunk.payload[61:76] = c_string(name, 15)
    if guid is not None:
        chunk.payload[-48:-32] = guid
    return chunk


def make_au(seed: Chunk, row: int, envelope: dict, guid: bytes, channels: int) -> Chunk:
    chunk = seed.clone()
    chunk.header[14:18] = b32(row)
    data = chunk.payload
    component = struct.pack("<III", *(envelope[key] for key in ("manufacturer", "type", "subtype")))
    if data[166:172] != b"46ia\x02\x00" or data[172:177] != b"<?xml":
        raise ValueError("Unexpected audio unit wrapper in template")
    data[132:144] = component
    data[83] = channels
    data[119] = channels
    length = u32(data, 152)
    xml = plistlib.dumps(envelope, fmt=plistlib.FMT_XML)
    xml += b"\0" * (-len(xml) % 4)
    data[152:156] = b32(len(xml))
    data[172 : 172 + length] = xml
    data[-20:-4] = guid
    return chunk


def make_track(seed: Chunk, row: int, guid: bytes, arrange: bool) -> Chunk:
    chunk = seed.clone()
    chunk.header[18:22] = b32(row)
    data = chunk.payload
    data[8:12] = b32(object_id(row))
    data[24:40] = guid
    if arrange:
        data[2] &= ~0x01
        data[3] = (data[3] & ~0x20) | (0x20 if row else 0)
        data[40] = (data[40] & ~0x20) | (0 if row else 0x20)
        data[43] = (data[43] & ~0x40) | (0 if row else 0x40)
    return chunk


def register_song_objects(
    data: bytearray, project: str, jobs: list[dict[str, str]]
) -> None:
    count = len(jobs)
    data[94:96] = b16(object_id(count - 1))
    for offset in (210, 214):
        data[offset : offset + 2] = b16(1)
    records = bytearray()
    legacy = bytearray()
    for group, get_id, purpose in (
        (20, object_id, "object-registry"),
        (23, automation_id, "automation-registry"),
    ):
        tail_24 = b32(group + 2) + b32(0)
        header = b32(group) + b32(get_id(NATIVE_AUDIO_TRACKS - 1))
        offset_24 = data.index(header, 7300) + 24
        offset_16 = data.index(header, offset_24) + 16
        if data[offset_24 : offset_24 + 8] != tail_24:
            raise ValueError("Unexpected Logic object registry sequence")
        records.clear()
        legacy.clear()
        for row, job in enumerate(jobs[NATIVE_AUDIO_TRACKS:], NATIVE_AUDIO_TRACKS):
            ref = b32(group) + b32(get_id(row))
            guid = identity(project, job["id"], purpose)
            records.extend(ref + guid)
            legacy.extend(ref + guid[:8])
        data[offset_16:offset_16] = legacy
        data[offset_24:offset_24] = records


def automation_graph(seed: Chunk, count: int) -> Chunk:
    chunk = seed.clone()
    data = chunk.payload
    if len(data) != 256 or data[160] != 0x20 or data[192:196] != b32(28):
        raise ValueError("Unexpected automation events in native template")
    data[20:22] = b16(count + 3)
    events = bytearray()
    for row in range(NATIVE_AUDIO_TRACKS, count):
        block = data[160:240]
        block[16:20] = b32(object_id(row))
        block[20:22] = b16(row + 1)
        block[32:36] = b32(automation_id(row))
        events.extend(block)
    data[240:240] = events
    return chunk


def build(plugin_name: str, jobs: list[dict[str, str]], output: Path) -> list[dict]:
    count = len(jobs)
    if count < NATIVE_AUDIO_TRACKS:
        raise ValueError("A project must contain at least two presets")
    header, template = unpack_project((TEMPLATE / PROJECT_DATA).read_bytes())
    delta = count - NATIVE_AUDIO_TRACKS
    code, channels = SETUP[plugin_name]
    if plugin_name == "Archetype Tim Henson X":
        # Repeated Multivoicer state changes crashed the AU host in a single process.
        with ThreadPoolExecutor(max_workers=4) as pool:
            envelopes = list(pool.map(isolated_envelope, jobs))
    else:
        plugin = load_plugin(str(COMPONENTS / f"{plugin_name}.component"))
        default, base = au_state(plugin.raw_state)
        envelopes = [preset_envelope(plugin, default, base, job) for job in jobs]
    if any(envelope["subtype"].to_bytes(4, "big") != code for envelope in envelopes):
        raise ValueError("Installed component identity does not match the project")
    strips = [c for c in template if c.kind == "AuCO" and c.group == AUDIO_CHANNELS]
    active_strip, idle_strip = strips[0], strips[2]
    native_au = next(
        c for c in template if c.kind == "AuCU" and c.group == AUDIO_CHANNELS and c.channel == 0 and c.row == 2
    )
    env_template = one(template, "Envi", (20, FIRST_OBJECT + 4))
    track_template = one(template, "Trak", ARRANGE, 1)
    auto_track_template = one(template, "Trak", AUTOMATION, 1)
    auto_graph_template = one(template, "EvSq", AUTOMATION)
    auto_seed = [one(template, kind, (23, 28)) for kind in ("MSeq", "Trak", "EvSq")]
    rows: list[dict] = []
    generated_strips: list[Chunk] = []
    environments: list[Chunk] = []
    arrange_tracks: list[Chunk] = []
    automation_tracks: list[Chunk] = []
    automation_seqs: list[Chunk] = []
    for row, (job, envelope) in enumerate(zip(jobs, envelopes, strict=True)):
        name = track_name(job)
        env_guid = identity(plugin_name, job["id"], "channel")
        generated_strips.append(make_strip(active_strip, row, name, env_guid))
        generated_strips.append(
            make_au(native_au, row, envelope, identity(plugin_name, job["id"], "au"), channels)
        )
        environments.append(make_env(env_template, row, count, name, env_guid))
        arrange_tracks.append(
            make_track(track_template, row, identity(plugin_name, job["id"], "track"), True)
        )
        automation_tracks.append(
            make_track(
                auto_track_template, row, identity(plugin_name, job["id"], "automation"), False
            )
        )
        if row >= NATIVE_AUDIO_TRACKS:
            for seed in auto_seed:
                chunk = seed.clone()
                chunk.header[10:14] = b32(automation_id(row))
                if chunk.kind == "MSeq":
                    chunk.payload[234:238] = b32(object_id(row))
                    chunk.payload[242:244] = b16(0xFFFF - row)
                automation_seqs.append(chunk)
        rows.append(
            {
                "track": row + 1,
                "track_name": name,
                "job_id": job["id"],
                "preset_sha256": job["preset_sha256"],
                "au_state_sha256": hashlib.sha256(envelope["jucePluginState"]).hexdigest(),
                "initially_enabled": row == 0,
            }
        )
    for row in range(count, count + 3):
        generated_strips.append(make_strip(idle_strip, row, f"Audio {row + 1}", None))

    chunks: list[Chunk] = []
    for original in template:
        chunk = original.clone()
        kind, group = chunk.kind, chunk.group
        data = chunk.payload
        if kind in ("UStk", "USEl"):
            continue
        if kind == "Song":
            register_song_objects(data, plugin_name, jobs)
        if group == AUDIO_CHANNELS:
            channel = chunk.channel
            if kind == "AuCn":
                if u16(data, 28) != NATIVE_AUDIO_STRIPS:
                    raise ValueError("Unexpected native audio channel count")
                data[26:28] = b16(u16(data, 26) + delta)
                data[28:30] = b16(count + 3)
                data.extend(b"\x01\0\0\0" * delta)
            if kind in ("AuCO", "AuCU") and channel < NATIVE_AUDIO_STRIPS:
                if kind == "AuCO" and channel == 0:
                    chunks.extend(generated_strips)
                continue
            if kind in ("AuCO", "AuCU") and channel < 0xFFFFFFFF:
                chunk.header[14:18] = b32(channel + delta)
        if kind == "Envi" and group[0] == 20:
            if group[1] in (FIRST_OBJECT, FIRST_OBJECT + 4):
                if group[1] == FIRST_OBJECT:
                    chunks.extend(environments)
                continue
            if group[1] in (72, 76, 80, 84):
                offset = after_name(data, 158)
                data[offset : offset + 2] = b16(u16(data, offset) + delta)
                data[82:84] = b16(u16(data, 82) + 66 * delta)
        if group in (ARRANGE, AUTOMATION):
            if kind == "Trak" and chunk.row < NATIVE_AUDIO_TRACKS:
                if chunk.row == 0:
                    chunks.extend(arrange_tracks if group == ARRANGE else automation_tracks)
                continue
            if kind == "Trak" and chunk.row != 0x7FFFFFFF:
                chunk.header[18:22] = b32(chunk.row + delta)
            if kind == "MSeq":
                data[-269:-265] = b32(u32(data, len(data) - 269) + 60 * delta)
            if kind == "EvSq" and group == AUTOMATION:
                chunk = automation_graph(auto_graph_template, count)
        if group == (23, 28) and kind == "EvSq":
            chunks.append(chunk)
            chunks.extend(automation_seqs)
            continue
        if group == (23, 20) and kind == "MSeq":
            data[242:244] = b16(0xFFFF - (count + 2))
        chunks.append(chunk)

    output_root = output.parent
    with tempfile.TemporaryDirectory(prefix=".logic-", dir=output_root) as staging:
        stage = Path(staging) / output.name
        shutil.copytree(TEMPLATE, stage)
        (stage / PROJECT_DATA).write_bytes(pack_project(header, chunks))
        for relative in (INFO, META):
            path = stage / relative
            document = plistlib.loads(path.read_bytes())
            if relative == META:
                document["NumberOfTracks"] = count
            else:
                document["VariantNames"]["0"] = output.stem
            path.write_bytes(plistlib.dumps(document, fmt=plistlib.FMT_BINARY))
        verify(stage, plugin_name, jobs, rows)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    return rows


def verify(project: Path, plugin_name: str, jobs: list[dict[str, str]], report: list[dict]) -> None:
    header, chunks = unpack_project((project / PROJECT_DATA).read_bytes())
    if pack_project(header, chunks) != (project / PROJECT_DATA).read_bytes():
        raise ValueError("Project chunk serialization differs")
    code, _ = SETUP[plugin_name]
    tracks = {
        c.row: c for c in chunks
        if c.kind == "Trak" and c.group == ARRANGE and c.payload and c.payload[0] == 1
    }
    environments = {
        c.group[1]: c for c in chunks
        if c.kind == "Envi" and c.group[0] == 20 and c.group[1] >= FIRST_OBJECT
    }
    units = {
        c.channel: c for c in chunks
        if c.kind == "AuCU" and c.group == AUDIO_CHANNELS and len(c.payload) >= 172
        and c.payload[132:140] == b"PSDNfmua"
    }
    expected_rows = set(range(len(jobs)))
    if tracks.keys() != expected_rows or units.keys() != expected_rows:
        raise ValueError("Track and Audio Unit counts do not match the queue")
    for row, job in enumerate(jobs):
        track = tracks[row].payload
        env = environments[u32(track, 8)].payload
        channel = u16(env, after_name(env, 158)) - 1
        if channel != row or environment_name(env) != track_name(job):
            raise ValueError(f"Track identity mismatch at row {row + 1}")
        if bool(track[3] & 0x20) != (row != 0):
            raise ValueError(f"Track power mismatch at row {row + 1}")
        payload = units[channel].payload
        if payload[140:144] != code[::-1]:
            raise ValueError(f"Audio Unit component mismatch at row {row + 1}")
        raw_envelope = bytes(payload[172 : 172 + u32(payload, 152)]).rstrip(b"\0")
        envelope, model = au_state(raw_envelope)
        if envelope["name"] != job["name"]:
            raise ValueError(f"Audio Unit preset name mismatch at row {row + 1}")
        expected = fields(source_element(job))
        actual = fields(model)
        if any(actual.get(field) != value for field, value in expected.items()):
            raise ValueError(f"Audio Unit fields did not serialize for {job['id']}")
        if hashlib.sha256(envelope["jucePluginState"]).hexdigest() != report[row]["au_state_sha256"]:
            raise ValueError(f"Audio Unit state checksum mismatch for {job['id']}")
    if plistlib.loads((project / META).read_bytes())["NumberOfTracks"] != len(jobs):
        raise ValueError("Logic project metadata track count differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plugin", choices=SETUP)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    queue = json.loads((LAB / "queue.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for plugin in ([args.plugin] if args.plugin else SETUP):
        jobs = sorted(
            (job for job in queue if job["plugin"] == plugin),
            key=lambda job: (job["artist"].casefold(), job["name"].casefold(), job["id"]),
        )[: args.limit]
        name = f"{plugin} - Artist Presets"
        if args.limit:
            name += f" ({args.limit} Track Check)"
        path = args.output / f"{name}.logicx"
        report = build(plugin, jobs, path)
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Verified {len(report)} serialized tracks in {path}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--read-au-state"]:
        read_au_state()
    else:
        main()
