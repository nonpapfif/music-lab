"""Run one local OSC1 holdout with an immutable first prediction and no interactive steps."""

import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
MODEL = ROOT / "model" / "osc1.npz"
RUN = ROOT / "official"
PUB = RUN / "exam-public"
GOLD = RUN / "exam-private"
INBOX = RUN / "inbox"
DECISION = RUN / "decision"
PROOF = RUN / "audit"
SCORE = RUN / "score"
FREEZE = PROOF / "freeze.json"
PYTHON = Path("/Users/elsholtzia/Music/tone/minifreak/.venv/bin/python")
REPO = Path("/Users/elsholtzia/Music/tone/minifreak")
RATE = 48000
PROFILE = ROOT / "inference_files.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create(path, data):
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)


def record(path, value):
    create(
        path,
        (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )


def event(label):
    with (PROOF / "events.jsonl").open("a") as handle:
        print(
            json.dumps(
                {"event": label, "time": datetime.now(UTC).isoformat()}
            ),
            file=handle,
            flush=True,
        )
        os.fsync(handle.fileno())


def paths(items, kind):
    return " ".join(f"({kind} {json.dumps(str(p))})" for p in items)


def infer_files():
    return [SRC / name for name in json.loads(PROFILE.read_text())]


def policy(role):
    policy_text = "(version 1)(allow default)(deny network*)"
    bytecode = [SRC / "__pycache__", REPO / "minifreak_lab" / "__pycache__"]
    policy_text += f"(deny file-read* {paths(bytecode, 'subpath')})"
    if role == "exam":
        denied = [DECISION, INBOX, SCORE, MODEL.parent, PROOF]
        policy_text += f"(deny file-read* {paths(denied, 'subpath')})"
        policy_text += f"(allow file-read* {paths([FREEZE], 'literal')})"
        policy_text += f"(deny file-write* {paths([ROOT], 'subpath')})"
        return policy_text + f"(allow file-write* {paths([GOLD, PUB], 'subpath')})"
    if role == "score":
        policy_text += f"(deny file-write* {paths([ROOT], 'subpath')})"
        return policy_text + f"(allow file-write* {paths([SCORE], 'subpath')})"
    runtime_paths = [
        Path(p)
        for p in (
            "/System",
            "/usr/lib",
            "/usr/share",
            "/dev",
            "/private/var/db/timezone",
            "/Library/Apple/System/Library",
        )
    ]
    runtime_paths += [PYTHON.resolve().parents[1], PYTHON.parents[1]]
    readable = [MODEL, INBOX / "reference.wav", *infer_files()]
    restricted = [
        Path(p)
        for p in (
            "/Users",
            "/Volumes",
            "/Library/Arturia",
            "/Library/Application Support/Arturia",
            "/private/tmp",
            "/private/var/folders",
            "/opt",
            "/cores",
        )
    ]
    policy_text += f"(deny file-read* {paths(restricted, 'subpath')})(deny file-write*)"
    policy_text += f"(allow file-read* {paths(runtime_paths, 'subpath')})"
    directories = [SRC, PYTHON.parent, MODEL.parent, INBOX]
    policy_text += f"(allow file-read* {paths(directories + readable, 'literal')})"
    return policy_text


def command(role, args):
    return [
        "/usr/bin/sandbox-exec",
        "-p",
        policy(role),
        str(PYTHON),
        "-B",
        *map(str, args),
    ]


def env(role):
    values = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if role in ("exam", "score"):
        values.update(
            HOME=os.environ["HOME"],
            PYTHONPATH=str(REPO),
            TMPDIR=os.environ.get("TMPDIR", "/tmp"),
        )
    return values


def execute(role, args, stdout=subprocess.PIPE):
    return subprocess.run(
        command(role, args),
        cwd="/",
        env=env(role),
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.PIPE,
        check=True,
    )


def probes():
    # Test a real open of opposite-side files, and the ability to start an Internet socket.
    script = """
import errno, json, socket, sys
out = {}
for name in sys.argv[1:]:
    try:
        with open(name, 'rb') as f: f.read(1)
    except PermissionError: out[name] = 'denied'
    else: raise RuntimeError('cross-boundary read allowed')
try:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
except PermissionError: out['network'] = 'denied'
else: raise RuntimeError('network socket allowed')
print(json.dumps(out))
"""
    result = {}
    for role, files in (
        ("infer", [GOLD / "probe", SRC / "exam.py"]),
        ("exam", [DECISION / "probe", MODEL]),
    ):
        r = execute(role, ["-c", script, *files])
        result[role] = json.loads(r.stdout)
    return result


def pcm_only(path):
    blob = path.read_bytes()
    if len(blob) > 4000000 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("Expected short PCM RIFF input")
    chunks = {}
    pos = 12
    while pos + 8 <= len(blob):
        tag, size = struct.unpack_from("<4sI", blob, pos)
        pos += 8
        if pos + size > len(blob):
            raise ValueError("Truncated WAV")
        if tag in (b"fmt ", b"data"):
            if tag in chunks:
                raise ValueError("Ambiguous WAV")
            chunks[tag] = blob[pos : pos + size]
        pos += size + size % 2
    fmt = chunks[b"fmt "]
    if len(fmt) != 16:
        raise ValueError("Expected standard PCM format")
    codec, channels, hz, _, align, bits = struct.unpack("<HHIIHH", fmt)
    if (codec, bits) not in [(1, 16), (1, 24), (1, 32), (3, 32)]:
        raise ValueError("Unexpected WAV encoding")
    if channels != 2 or hz != RATE or len(chunks[b"data"]) != 2 * RATE * align:
        raise ValueError("Unexpected channel count, sample rate, or duration")
    payload = b"WAVE" + b"".join(
        struct.pack("<4sI", k, len(chunks[k])) + chunks[k] for k in (b"fmt ", b"data")
    )
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def frozen_files():
    files = [Path(__file__).resolve(), PROFILE, MODEL, *sorted(SRC.glob("*.py"))]
    files.extend(sorted((REPO / "minifreak_lab").glob("*.py")))
    return {str(p): digest(p) for p in files}


def main():
    os.umask(0o077)
    if sys.argv[1:] != ["run"]:
        raise SystemExit("Expected run")
    RUN.mkdir(exist_ok=False)
    for folder in (PROOF, DECISION, INBOX):
        folder.mkdir()
    hashes = frozen_files()
    record(
        FREEZE,
        {
            "sha256": hashes,
            "note": 60,
            "velocity": 90,
            "sample_rate": RATE,
            "challenge_count": 1,
            "prediction_count": 1,
            "fx": False,
            "platform": platform.platform(),
            "python": sys.version,
            "libraries": {
                key: metadata.version(key) for key in ("numpy", "pedalboard")
            },
            "exam_policy": policy("exam"),
            "inference_policy": policy("infer"),
            "scoring_policy": policy("score"),
        },
    )
    event("model_and_protocol_frozen")
    GOLD.mkdir()
    create(GOLD / "probe", b"exam side")
    create(DECISION / "probe", b"inference side")
    record(PROOF / "isolation.json", probes())
    (GOLD / "probe").unlink()
    GOLD.rmdir()
    event("cross_reads_and_network_denied")
    execute(
        "exam",
        [
            SRC / "exam.py",
            "--freeze",
            FREEZE,
            "--public-dir",
            PUB,
            "--private-dir",
            GOLD,
        ],
        stdout=subprocess.DEVNULL,
    )
    if {p.name for p in PUB.iterdir()} != {"reference.wav"}:
        raise ValueError("Unexpected public output")
    create(INBOX / "reference.wav", pcm_only(PUB / "reference.wav"))
    record(
        PROOF / "issued.json",
        {
            "exam_wav_sha256": digest(PUB / "reference.wav"),
            "input_sha256": digest(INBOX / "reference.wav"),
            "truth_sha256": digest(GOLD / "truth.json"),
        },
    )
    event("anonymous_audio_delivered")
    r = execute(
        "infer", [SRC / "infer.py", "--wav", INBOX / "reference.wav", "--model", MODEL]
    )
    prediction = json.loads(r.stdout)
    if set(prediction) != {"engine", "knobs"}:
        raise ValueError("Unexpected prediction schema")
    submitted = DECISION / "candidate.json"
    record(submitted, prediction)
    seal = digest(submitted)
    record(
        PROOF / "seal.json",
        {
            "candidate_sha256": seal,
            "model_sha256": digest(MODEL),
            "freeze_sha256": digest(FREEZE),
            "input_sha256": digest(INBOX / "reference.wav"),
        },
    )
    event("prediction_sealed")
    if (
        digest(GOLD / "truth.json")
        != json.loads((PROOF / "issued.json").read_bytes())["truth_sha256"]
    ):
        raise RuntimeError("Committed answer changed")
    if hashes != frozen_files():
        raise RuntimeError("Frozen assets changed")
    execute(
        "score",
        [
            SRC / "score.py",
            "--candidate",
            submitted,
            "--candidate-sha256",
            seal,
            "--freeze",
            FREEZE,
            "--truth",
            GOLD / "truth.json",
            "--reference",
            PUB / "reference.wav",
            "--out",
            SCORE,
        ],
        stdout=subprocess.DEVNULL,
    )
    if seal != digest(submitted):
        raise RuntimeError("Candidate changed")
    event("scoring_complete")
    print("Completed single sealed trial.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        if PROOF.is_dir():
            (PROOF / "failure.log").write_bytes(error.stderr or b"")
        raise SystemExit(f"Child exited with code {error.returncode}.")
