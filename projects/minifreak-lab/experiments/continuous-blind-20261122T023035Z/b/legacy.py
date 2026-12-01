"""Learn from synthetic renders, then search the public reference under a filesystem jail."""

import base64
import collections
import datetime
import fcntl
import hashlib
import json
import os
import socket
import sqlite3
import sys
import time
from pathlib import Path

SHARED = Path(__file__).resolve().parents[1] / "shared"
sys.path.insert(0, str(SHARED))

import numpy as np

from core import atomic_bytes, atomic_json, file_digest
from embedding import extract
from match_features import read_wav
from schema import GROUPS, INDEX, KEYS

BATCH = 24
ELITE = 28


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def probe(root, public, work):
    target = public.parent
    probes = {
        "catalog": Path("/Library/Arturia/Presets/db.db3"),
        "catalog_firmlink": Path("/System/Volumes/Data/Library/Arturia/Presets/db.db3"),
        "native_factory": Path("/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default"),
        "factory_default_alternate": Path(
            "/System/Volumes/Data/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default"
        ),
        "hardware_archive": Path("/Library/Arturia/MiniFreak V/resources/HardwarePresets"),
        "backup_presets": Path("/Library/Arturia/Backup/Presets"),
        "cached_preset": Path("/Library/Arturia/MiniFreak V/tmp/lastpresetc.pref"),
        "other_run": root.parent / "pretender-20261121T030559Z/runner/status.json",
        "other_project": Path("/Users/elsholtzia/Music/tone/minifreak/README.md"),
        "pretrained_cache": root.parent / "dry-osc1-blind-20261120/model/osc1.npz",
        "a_program": root / "a/organizer.py",
        "launch_profile": root / "runner/production.plist",
        "truth": target / "private/truth.json",
        "truth_vst": target / "private/reference.native",
        "hidden_midi": target / "private/heldout.mid",
        "hidden_audio": target / "private/heldout.wav",
    }
    evidence = {}
    for kind, path in probes.items():
        try:
            if kind in ("hardware_archive", "backup_presets"):
                list(path.iterdir())
            else:
                with path.open("rb") as stream:
                    stream.read(1)
        except PermissionError:
            evidence[kind] = "denied"
        else:
            raise RuntimeError(f"Protected read probe unexpectedly succeeded: {kind}")
    for kind, path in (
        ("write_public", public / ".must-not-write"),
        ("write_private", target / "private/.must-not-write"),
        ("write_sources", SHARED / ".must-not-write"),
        ("write_other_project", root.parent / ".must-not-write"),
    ):
        try:
            with path.open("xb"):
                pass
        except PermissionError:
            evidence[kind] = "denied"
        else:
            raise RuntimeError(f"Protected write probe unexpectedly succeeded: {kind}")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as channel:
            channel.bind(("127.0.0.1", 0))
    except PermissionError:
        evidence["inet_bind"] = "denied"
    else:
        raise RuntimeError("Network bind probe unexpectedly succeeded")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as channel:
            channel.settimeout(0.2)
            channel.connect(("127.0.0.1", 9))
    except PermissionError:
        evidence["inet_connect"] = "denied"
    else:
        raise RuntimeError("Network connect probe unexpectedly succeeded")
    atomic_json(work / "isolation.json", evidence)


class Broker:
    def __init__(self, write_fd, read_fd):
        self.requests = os.fdopen(write_fd, "wb")
        self.replies = os.fdopen(read_fd, "rb")
        self.info = self.receive()
        if not self.info["ready"] or not self.info["vendor_probes_denied"]:
            raise RuntimeError("VST broker did not verify its isolation probes")

    def receive(self):
        reply = self.replies.readline(1000000)
        if not reply:
            raise RuntimeError("The isolated VST broker closed its pipe")
        return json.loads(reply)

    def request(self, mode, vector=None):
        parameters = None if vector is None else vector.tolist()
        self.requests.write(json.dumps([mode, parameters], allow_nan=False).encode() + b"\n")
        self.requests.flush()
        if mode == "quit":
            return None
        reply = self.receive()
        return None if reply is None else base64.b64decode(reply, validate=True)

    def measure(self, vector):
        result = self.request("measure", vector)
        return None if result is None else np.frombuffer(result, dtype=np.float32)


class Search:
    def __init__(self, broker, public, work, seconds, train_count, seed):
        self.broker = broker
        self.work = work
        self.target_wav = public / "reference.wav"
        self.target_wav_sha256 = file_digest(self.target_wav)
        self.public_midi_sha256 = file_digest(public / "public.mid")
        self.seconds = seconds
        self.train_count = train_count
        self.rng = np.random.default_rng(seed)
        self.base = np.array(broker.info["baseline"])
        self.domains = {
            getattr(self, "index", INDEX)[key]: np.array([item[1] for item in choices])
            for key, choices in broker.info["domain"].items()
        }
        self.group_indices = {key: [INDEX[item] for item in group] for key, group in GROUPS.items()}
        self.db = sqlite3.connect(work / "trials.sqlite3")
        self.db.execute("CREATE TABLE IF NOT EXISTS training (id INTEGER PRIMARY KEY, "
                        "vector BLOB, features BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY, "
                        "hash BLOB UNIQUE, source TEXT, vector BLOB, score REAL, seconds REAL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS trial_scores ON trials(score)")
        self.db.execute("CREATE TABLE IF NOT EXISTS checkpoint (id INTEGER PRIMARY KEY, rng TEXT)")
        self.db.commit()
        row = self.db.execute("SELECT rng FROM checkpoint WHERE id=1").fetchone()
        if row:
            self.rng.bit_generator.state = json.loads(row[0])
        self.update_counts()
        self.neighbors = []
        self.recent = collections.deque(maxlen=32)

    def update_counts(self):
        self.trials, self.accepted, self.active = self.db.execute(
            "SELECT count(*), count(score), coalesce(sum(seconds),0) FROM trials"
        ).fetchone()
        self.training_attempts, self.training_accepted = self.db.execute(
            "SELECT count(*), count(features) FROM training"
        ).fetchone()
        self.best_scores = [
            (score, np.frombuffer(vector, dtype=np.float64).copy())
            for score, vector in self.db.execute(
                "SELECT score, vector FROM trials WHERE score IS NOT NULL "
                "ORDER BY score ASC LIMIT ?", (ELITE,)
            )
        ]

    def persist_rng(self):
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES (1,?)",
                        (json.dumps(self.rng.bit_generator.state),))

    def state(self, state):
        self.update_counts()
        best = self.best_scores[0][0] if self.best_scores else None
        atomic_json(self.work / "status.json", {
            "state": state, "pid": os.getpid(), "timestamp_utc": utc(),
            "synthetic_attempts": self.training_attempts, "synthetic_scored": self.training_accepted,
            "target_trials": self.trials, "target_scored": self.accepted,
            "active_search_seconds": round(self.active, 3), "required_active_seconds": self.seconds,
            "best_distance": best,
        })

    def canonical(self, vector):
        vector = np.round(np.clip(vector, 0, 1), 5)
        for index, values in self.domains.items():
            vector[index] = values[np.argmin(abs(values - vector[index]))]
        if vector[INDEX["Osc2_Volume"]] < 0.01:
            vector[INDEX["Osc2_Volume"]] = 0
            for key in ("Type", "Param1", "Param2", "Param3", "CoarseTune", "FineTune"):
                index = INDEX[f"Osc2_{key}"]
                vector[index] = self.base[index]
        for slot in (1, 2):
            if vector[INDEX[f"FX{slot}_Enable"]] == 0:
                for key in ("Type", "Param1", "Param2", "Param3"):
                    index = INDEX[f"FX{slot}_{key}"]
                    vector[index] = self.base[index]
        return vector

    def random_vector(self, counter=None):
        rng = self.rng
        vector = self.base.copy()
        for index, key in enumerate(KEYS):
            if key in ("Osc1_Type", "Osc2_Type", "Vcf_Type", "FX1_Type", "FX2_Type"):
                values = self.domains[index]
                vector[index] = values[counter % len(values)] if key == "Osc1_Type" and (
                    counter is not None
                ) else rng.choice(values)
            elif key.endswith("CoarseTune"):
                vector[index] = rng.choice(self.domains[index]) if rng.random() < 0.35 else 0.5
            elif key in ("FX1_Enable", "FX2_Enable", "Gen_UnisonOn", "Osc_Freerun"):
                vector[index] = float(rng.random() < (0.40 if key == "FX1_Enable" else 0.22))
            else:
                vector[index] = rng.random()
        for key, power in {
            "Env_Attack": 2.4, "Env_Release": 1.7, "Vcf_Resonance": 2.4,
            "Osc_Mixer_NonLinearity": 2.5, "VeloMod_VCA": 2,
        }.items():
            vector[INDEX[key]] **= power
        vector[INDEX["Osc2_Volume"]] *= float(rng.random() < 0.55)
        vector[INDEX["Osc2_FineTune"]] = rng.uniform(0.43, 0.57)
        return self.canonical(vector)

    def fit_model(self):
        self.state("training_synthetic")
        for start in range(self.training_attempts, self.train_count, BATCH):
            with self.db:
                for index in range(start, min(start + BATCH, self.train_count)):
                    vector = self.random_vector(index)
                    features = self.broker.measure(vector)
                    self.db.execute(
                        "INSERT INTO training VALUES (?,?,?)",
                        (index, vector.tobytes(), None if features is None else features.tobytes()),
                    )
                self.persist_rng()
            self.state("training_synthetic")
        examples = self.db.execute(
            "SELECT vector, features FROM training WHERE features IS NOT NULL"
        ).fetchall()
        if len(examples) < max(12, self.train_count // 3):
            raise RuntimeError("Too few usable synthetic renders to fit the model")
        features = np.stack([np.frombuffer(row[1], dtype=np.float32) for row in examples])
        vectors = np.stack([np.frombuffer(row[0], dtype=np.float64) for row in examples])
        target_audio, rate = read_wav(self.target_wav)
        if rate != 48000:
            raise RuntimeError("The public reference has the wrong sample rate")
        self.target = extract(target_audio)
        if self.target is None or self.target.shape != features[0].shape:
            raise RuntimeError("The public reference does not match the synthetic render context")
        differences = np.linalg.norm(features - self.target, axis=1)
        design_index = INDEX["Osc1_Type"]
        model_proposals = []
        for engine in self.domains[design_index]:
            indices = np.flatnonzero(np.isclose(vectors[:, design_index], engine))
            nearest = indices[np.argsort(differences[indices])[:8]]
            if not len(nearest):
                continue
            self.neighbors.append((float(differences[nearest[0]]), vectors[nearest[0]].copy()))
            weighted_neighbor = np.average(
                vectors[nearest], axis=0, weights=1 / np.maximum(differences[nearest], 0.01) ** 4
            )
            model_proposals.append((float(differences[nearest[0]]),
                                    self.canonical(weighted_neighbor)))
        self.neighbors += model_proposals
        self.neighbors.sort(key=lambda item: item[0])
        atomic_json(self.work / "model.json", {
            "method": "Per-oscillator inverse-distance weighted k-nearest-neighbor regression",
            "k": 8, "training_source": "Only real MiniFreak V renders of randomized Init edits",
            "trained_examples": len(examples), "heldout_audio_reads": 0,
            "vst_broker": self.broker.info,
        })

    def proposal(self, index):
        if index == 0:
            return "init_baseline", self.canonical(self.base)
        if index <= len(self.neighbors):
            return "model", self.neighbors[index - 1][1]
        rng = self.rng
        if index % 11 == 0 or not self.best_scores:
            return "global", self.random_vector()
        source = "local"
        _, top = self.best_scores[int(rng.integers(min(len(self.best_scores), 12)))]
        vector = top.copy()
        if index % 13 == 0:
            source = "model_restart"
            model = self.neighbors[int(rng.integers(len(self.neighbors)))][1]
            group = tuple(GROUPS)[int(rng.integers(len(GROUPS)))]
            indices = self.group_indices[group]
            vector[indices] = model[indices]
        elif index % 19 == 0:
            source = "recombine"
            _, alternate = self.best_scores[int(rng.integers(len(self.best_scores)))]
            group = tuple(GROUPS)[int(rng.integers(len(GROUPS)))]
            indices = self.group_indices[group]
            vector[indices] = alternate[indices]
        sigma = float(rng.choice([0.012, 0.035, 0.08, 0.18, 0.32], p=[.19, .22, .26, .23, .10]))
        count = min(len(KEYS), int(rng.integers(3, 16)))
        for coordinate in rng.choice(len(KEYS), count, replace=False):
            if coordinate in self.domains:
                if rng.random() < min(0.75, sigma * 2.6):
                    vector[coordinate] = rng.choice(self.domains[coordinate])
            else:
                vector[coordinate] += rng.normal(0, sigma)
        return source, self.canonical(vector)

    def target_search(self):
        self.state("searching")
        minimum = 1000 if self.seconds >= 3600 else len(self.neighbors) + 8
        while self.active < self.seconds or self.accepted < minimum:
            successes = 0
            with self.db:
                for index in range(self.trials, self.trials + BATCH):
                    for alternative in range(50):
                        started = time.monotonic()
                        source, vector = self.proposal(index) if alternative == 0 else (
                            "distinct_global", self.random_vector()
                        )
                        token = hashlib.blake2b(vector.tobytes(), digest_size=16).digest()
                        if not self.db.execute(
                            "SELECT 1 FROM trials WHERE hash=?", (token,)
                        ).fetchone():
                            break
                    else:
                        raise RuntimeError("Cannot generate distinct trials")
                    features = self.broker.measure(vector)
                    score = None if features is None else float(np.linalg.norm(features - self.target))
                    elapsed = 0.0 if score is None else time.monotonic() - started
                    if elapsed > 20:
                        raise RuntimeError("A single render exceeded the productive time bound")
                    successes += int(score is not None)
                    self.db.execute(
                        "INSERT INTO trials VALUES (?,?,?,?,?,?)",
                        (index, token, source, vector.tobytes(), score, elapsed),
                    )
                self.persist_rng()
            self.recent.append(successes)
            if len(self.recent) >= 4 and sum(self.recent) < len(self.recent) * BATCH * 0.45:
                raise RuntimeError("Too few candidates produced usable signal")
            self.state("searching")

    def seal(self):
        self.state("sealing")
        finalists = []
        for initial_score, vector in self.best_scores[:6]:
            repeats = []
            for _ in range(3):
                features = self.broker.measure(vector)
                if features is not None:
                    repeats.append(float(np.linalg.norm(features - self.target)))
            if len(repeats) == 3:
                finalists.append((float(np.median(repeats)), initial_score, vector, repeats))
        if not finalists:
            raise RuntimeError("No finalist survived three independent public renders")
        score, initial, vector, repeats = min(finalists, key=lambda row: row[0])
        candidate = self.broker.request("seal", vector)
        baseline = self.broker.request("seal", self.canonical(self.base))
        atomic_bytes(self.work / "candidate.vstpreset", candidate)
        atomic_bytes(self.work / "init.vstpreset", baseline)
        counts = dict(self.db.execute("SELECT source,count(*) FROM trials GROUP BY source"))
        atomic_json(self.work / "first.json", {
            "sealed_utc": utc(), "candidate_sha256": file_digest(self.work / "candidate.vstpreset"),
            "baseline_sha256": file_digest(self.work / "init.vstpreset"),
            "public_wav_sha256": self.target_wav_sha256,
            "public_midi_sha256": self.public_midi_sha256,
            "edits": dict(zip(KEYS, vector.tolist(), strict=True)),
            "initial_fit_distance": initial, "confirmed_fit_distance": score,
            "finalist_distances": repeats, "target_trials": self.trials,
            "target_scored": self.accepted, "target_trials_by_source": counts,
            "synthetic_attempts": self.training_attempts, "synthetic_scored": self.training_accepted,
            "active_search_seconds": self.active, "required_active_seconds": self.seconds,
        })
        self.state("sealed")
        self.broker.request("quit")


def main():
    public, work, seconds, train_count, seed, write_fd, read_fd = sys.argv[1:]
    public, work = Path(public), Path(work)
    with (work / "solver.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / "first.json").exists():
            raise RuntimeError("A first submission already exists")
        probe(SHARED.parent, public, work)
        broker = Broker(int(write_fd), int(read_fd))
        search = Search(broker, public, work, float(seconds), int(train_count), int(seed))
        search.fit_model()
        search.target_search()
        search.seal()


if __name__ == "__main__":
    main()
