"""Search one side of a fixed render-budget pair using public audio and MIDI."""

import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

BIN = Path(__file__).resolve().parent
sys.path[:0] = [str(BIN), str(BIN.parent / "shared")]

from channel import Broker
from collect import randomized
from core import atomic_bytes, atomic_json, file_digest
from embedding import extract
from legacy import Search, utc
from match_features import read_wav
from model_fit import KNOBS, MATRICES, fit_models, open_fit, read_banks
from schema import EXTENDED_GROUPS, EXTENDED_KEYS, GROUPS, KEYS

FINALISTS = 3
REPEATS = 2
BATCH = 8
MIN_GOOD = 0.66


def denied_read(path, directory=False):
    try:
        if directory:
            list(path.iterdir())
        else:
            with path.open("rb") as stream:
                stream.read(1)
    except PermissionError:
        return True
    raise RuntimeError("A protected input was accessible")


def probe(public, work):
    import socket

    root = BIN.parent
    parent = public.parent
    old = root.parent / "blind-factory-20261121T163938Z"
    routes = {
        "factory_catalog": (Path("/Library/Arturia/Presets/db.db3"), False),
        "factory_firmlink": (Path("/System/Volumes/Data/Library/Arturia/Presets/db.db3"), False),
        "factory_file": (Path("/Library/Arturia/Presets/MiniFreak V/Factory/Factory/Default"), False),
        "vendor_cache": (Path("/Library/Arturia/MiniFreak V/tmp/lastpresetc.pref"), False),
        "hardware": (Path("/Library/Arturia/MiniFreak V/resources/HardwarePresets"), True),
        "vendor_backup": (Path("/Library/Arturia/Backup/Presets"), True),
        "old_experiment": (old / "runner/production-status.json", False),
        "old_candidate_cache": (old / "production/case-03/work/trials.sqlite3", False),
        "historic_pad_rerank": (root.parent / "pad-rerank-20261122T023031Z", True),
        "author_code": (root / "a/organizer.py", False),
        "selection": (parent / "private/truth.json", False),
        "target_archive": (parent / "private/reference.native", False),
        "heldout_audio": (parent / "private/heldout.wav", False),
        "heldout_midi": (parent / "private/heldout.mid", False),
        "other_side_workspace": (
            parent / ("challenger/work" if work.parent.name == "incumbent" else "incumbent/work"),
            True,
        ),
        "other_project": (Path("/Users/elsholtzia/Music/tone/minifreak/README.md"), False),
    }
    seen = {key: denied_read(path, directory) for key, (path, directory) in routes.items()}
    for key, folder in (("public_write", public), ("vault_write", parent / "private"),
                        ("model_write", root / "datasets")):
        try:
            fd = os.open(folder / ".probe-write", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except PermissionError:
            seen[key] = True
        else:
            os.close(fd)
            raise RuntimeError("A protected destination was writable")
    for kind in ("bind", "connect"):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as channel:
            try:
                if kind == "bind":
                    channel.bind(("127.0.0.1", 0))
                else:
                    channel.settimeout(0.15)
                    channel.connect(("127.0.0.1", 9))
            except PermissionError:
                seen[f"network_{kind}"] = True
            else:
                raise RuntimeError(f"Network {kind} was accessible")
    atomic_json(work / "isolation.json", seen)


class PairSearch(Search):
    def __init__(self, broker, public, work, budget, strategy, seed, bank_paths, profile):
        self.strategy = strategy
        self.budget = budget
        self.bank_paths = bank_paths
        self.profile = profile
        self.extended = strategy != "old"
        self.keys = EXTENDED_KEYS if self.extended else KEYS
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.delta_fit = {}
        self.bank_rows = None
        if tuple(broker.info["keys"]) != self.keys:
            raise RuntimeError("Search strategy and renderer schema mismatch")
        super().__init__(broker, public, work, 0, 48, seed)
        self.db.execute("PRAGMA temp_store=MEMORY")
        self.db.execute("ALTER TABLE trials ADD COLUMN metric TEXT") if "metric" not in {
            row[1] for row in self.db.execute("PRAGMA table_info(trials)")
        } else None
        self.db.execute("CREATE TABLE IF NOT EXISTS adaptation (id INTEGER PRIMARY KEY, record TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS confirmations ("
                        "candidate INTEGER, repeat INTEGER, score REAL, PRIMARY KEY(candidate,repeat))")
        self.db.execute("CREATE TABLE IF NOT EXISTS identity (id INTEGER PRIMARY KEY, config TEXT)")
        identity = json.dumps({
            "strategy": strategy, "profile": profile, "budget": budget, "seed": seed,
            "bank": [file_digest(path) for path in bank_paths],
            "target": self.target_wav_sha256, "midi": self.public_midi_sha256,
        }, sort_keys=True)
        old = self.db.execute("SELECT config FROM identity WHERE id=1").fetchone()
        if old is not None and old[0] != identity:
            raise RuntimeError("Search settings changed after checkpoint creation")
        self.db.execute("INSERT OR IGNORE INTO identity VALUES (1,?)", (identity,))
        self.db.commit()
        self.target = None
        if self.extended:
            self.group_indices = {
                key: [self.index[item] for item in group]
                for key, group in {**GROUPS, **EXTENDED_GROUPS}.items()
            }

    def state(self, state):
        self.update_counts()
        confirmations = self.db.execute("SELECT count(*) FROM confirmations").fetchone()[0]
        min_score = self.db.execute(
            "SELECT min(CAST(json_extract(metric,'$.score') AS REAL)) FROM trials WHERE metric IS NOT NULL"
        ).fetchone()[0]
        atomic_json(self.work / "status.json", {
            "state": state, "pid": os.getpid(), "timestamp_utc": utc(), "model": self.strategy,
            "objective_render_budget": self.budget, "objective_renders": self.trials + confirmations,
            "target_scored": self.accepted, "active_comparison_seconds": self.active,
            "public_best_distance": min_score, "local_synthetic_attempted": self.training_attempts,
            "local_synthetic_scored": self.training_accepted,
            "reuse_examples": self.bank_rows,
        })

    def canonical(self, vector):
        vector = super().canonical(vector)
        if self.extended:
            if not vector[self.index["FX3_Enable"]]:
                for key in ("FX3_Type", "FX3_Param1", "FX3_Param2", "FX3_Param3"):
                    i = self.index[key]
                    vector[i] = self.base[i]
            if abs(vector[self.index["Mx_Dot_11"]] - .5) < .012:
                for key in ("LFO1_Wave", "LFO1_Rate", "Mx_Dot_11"):
                    i = self.index[key]
                    vector[i] = self.base[i]
        return vector

    def load_bank(self):
        if not self.bank_paths:
            raise RuntimeError("An extended model requires frozen synthetic examples")
        by_context, engines = read_banks(self.bank_paths, self.public_midi_sha256)
        data = by_context["fit"]
        self.bank_rows = len(data)
        if self.bank_rows < 200:
            raise RuntimeError("Reusable model does not cover the oscillator design")
        reference, rate = read_wav(self.target_wav)
        if rate != 48000:
            raise RuntimeError("Target audio has the wrong sample rate")
        self.target = extract(reference)
        self.state("fitting_reusable_corpus")
        distances = np.array([np.linalg.norm(self.target - row[4]) for row in data])
        self.neighbors = [(float(distances[idx]), data[idx][3].copy())
                          for idx in np.argsort(distances)[:min(len(data), 24)]]
        path = self.profile.get("regressor")
        if path is None:
            self.delta_fit = fit_models(by_context, engines)
        else:
            regressor = Path(path["path"])
            if file_digest(regressor) != path["sha256"]:
                raise RuntimeError("Reusable fitted model changed before inference")
            self.delta_fit = open_fit(regressor)
            if set(self.delta_fit) - {item[1] for item in engines}:
                raise RuntimeError("Stored model references an invalid oscillator engine")
        atomic_json(self.work / "model.json", {
            "strategy": self.strategy, "synthetic_examples": self.bank_rows,
            "register_gate_synthetic_examples": len(by_context["register-gate"]),
            "fitted_engine_jacobians": len(self.delta_fit),
            "reused_fitted_model": path,
            "bank_hashes": [file_digest(path) for path in self.bank_paths],
            "vst_broker": self.broker.info,
        })

    def knob_indices(self):
        return [self.index[key] for key in KNOBS]

    def measured_delta(self, vector, current_features, metric):
        engine = vector[self.index["Osc1_Type"]]
        if engine not in self.delta_fit:
            return None
        beta, ids, reliability, register = self.delta_fit[engine]
        coords = self.knob_indices()
        p = vector[coords] - .5
        jacobian = beta[:3].copy()
        for term, (left, right) in enumerate(MATRICES, start=3):
            jacobian[left] += beta[term] * p[right]
            jacobian[right] += beta[term] * p[left]
        residual = self.target - current_features
        correction = np.linalg.solve(jacobian @ jacobian.T + np.diag(.025 / reliability),
                                     jacobian @ residual)
        correction = np.clip(correction, -.28, .28)
        output = vector.copy()
        output[coords] += correction
        after = self.canonical(output)
        if np.max(np.abs(after[coords] - vector[coords])) < 1e-4:
            return None
        projection = correction @ jacobian
        return after, {
            "route": "measured-single-and-pair-delta",
            "oscillator": float(engine), "synthetic_examples": ids,
            "register_gate_examples": register,
            "register_gate_reliability": dict(zip(KNOBS, reliability.tolist(), strict=True)),
            "before_controls": dict(zip(KNOBS, vector[coords].tolist(), strict=True)),
            "applied_normalized_delta": dict(zip(KNOBS, (after[coords] - vector[coords]).tolist(),
                                                 strict=True)),
            "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
            "estimated_change_rms": float(np.sqrt(np.mean(projection ** 2))),
            "before_public_distance": metric,
        }

    def data_proposal(self, index):
        if index == 0:
            return "init", self.canonical(self.base), None
        if index < 5:
            ranked = self.neighbors[index - 1][1]
            return "corpus_neighbor", self.canonical(ranked), None
        leading = self.db.execute(
            "SELECT id, vector, metric FROM trials WHERE metric IS NOT NULL ORDER BY score LIMIT 1"
        ).fetchone()
        if leading is None or index % 11 == 0:
            return "global", self.canonical(randomized(
                self.base, self.broker.info["domain"], self.rng, self.profile["revision"], index
            )), None
        vector = np.frombuffer(leading[1], dtype=np.float64).copy()
        parts = json.loads(leading[2])
        # Feature rows from scored VST runs are already committed to the same checkpoint.
        if index in (5, 6) or index % self.profile["delta_interval"] == 0:
            fitted = self.db.execute("SELECT feature FROM embeddings WHERE id=?", (leading[0],)).fetchone()
            if fitted is not None:
                proposal = self.measured_delta(vector, np.frombuffer(fitted[0], dtype=np.float32),
                                               parts["score"])
                if proposal is not None:
                    return "measured_delta", *proposal
        components = parts["components"]
        rank = {
            "spectrum": ("oscillator", "oscillator_detail", "filter", "modulation"),
            "attack": ("envelope", "voice", "modulation"),
            "release": ("envelope", "fx1", "fx2", "fx3"),
            "tails": ("envelope", "fx1", "fx2", "fx3"),
            "stereo": ("unison", "fx1", "fx2", "fx3", "modulation"),
        }
        error = max(components, key=components.get)
        families = rank[error]
        if index % 5 == 0:
            family = tuple(self.group_indices)[int(self.rng.integers(len(self.group_indices)))]
        else:
            family = str(self.rng.choice(families))
        if index % self.profile["modulation_interval"] == 0:
            family = "modulation"
        before = vector.copy()
        for coordinate in self.group_indices[family]:
            if coordinate in self.domains:
                if self.rng.random() < .38:
                    vector[coordinate] = self.rng.choice(self.domains[coordinate])
            elif self.rng.random() < .72:
                vector[coordinate] += self.rng.normal(0, self.rng.choice([.035, .10, .23]))
        if family == "modulation" and index % 2 == 0:
            vector[self.index["Mx_Dot_11"]] = self.rng.choice([.22, .34, .66, .78])
        after = self.canonical(vector)
        edits = {self.keys[i]: float(after[i] - before[i]) for i in range(len(self.keys))
                 if abs(after[i] - before[i]) > 1e-5}
        return f"residual_{family}", after, {
            "route": family, "largest_public_component": error, "normalized_deltas": edits,
            "before_public_distance": parts["score"],
        }

    def generate(self, index):
        if self.extended:
            return self.data_proposal(index)
        source, vector = self.proposal(index)
        return source, vector, None

    def search_pair(self):
        self.db.execute("CREATE TABLE IF NOT EXISTS embeddings (id INTEGER PRIMARY KEY, feature BLOB)")
        self.db.commit()
        proposal_limit = self.budget - FINALISTS * REPEATS
        self.state("paired_public_search")
        while self.trials < proposal_limit:
            with self.db:
                for index in range(self.trials, min(proposal_limit, self.trials + BATCH)):
                    for repeat in range(60):
                        if repeat == 0:
                            source, vector, event = self.generate(index)
                        elif self.extended:
                            source, event = "distinct_global", None
                            vector = self.canonical(randomized(
                                self.base, self.broker.info["domain"], self.rng,
                                self.profile["revision"], index + repeat,
                            ))
                        else:
                            source, vector, event = "distinct_global", self.random_vector(), None
                        token = hashlib.blake2b(vector.tobytes(), digest_size=16).digest()
                        if not self.db.execute("SELECT 1 FROM trials WHERE hash=?", (token,)).fetchone():
                            break
                    else:
                        raise RuntimeError("Unable to generate a fresh comparison")
                    started = time.monotonic()
                    features, metric = self.broker.score(vector)
                    total = time.monotonic() - started
                    score = None if metric is None else (
                        metric["score"] if self.extended else float(np.linalg.norm(self.target - features))
                    )
                    self.db.execute(
                        "INSERT INTO trials VALUES (?,?,?,?,?,?,?)",
                        (index, token, source, vector.tobytes(), score, total,
                         json.dumps(metric) if metric is not None else None),
                    )
                    if self.extended and features is not None:
                        self.db.execute("INSERT INTO embeddings VALUES (?,?)",
                                        (index, features.tobytes()))
                    if event and event.get("normalized_deltas", True):
                        event["candidate_trial"] = index
                        event["actual_candidate_public_distance"] = (
                            None if metric is None else metric["score"]
                        )
                        self.db.execute("INSERT INTO adaptation VALUES (?,?)",
                                        (index, json.dumps(event)))
                self.persist_rng()
            self.state("paired_public_search")

    def verify_and_seal(self):
        public_candidates = self.db.execute(
            "SELECT id,vector FROM trials WHERE metric IS NOT NULL "
            "ORDER BY CAST(json_extract(metric,'$.score') AS REAL),id LIMIT ?", (FINALISTS,)
        ).fetchall()
        if len(public_candidates) != FINALISTS or self.accepted < (self.budget - 6) * MIN_GOOD:
            raise RuntimeError("Too many paired comparisons were silent")
        finalist_results = []
        for rid, raw in public_candidates:
            candidate = np.frombuffer(raw, dtype=np.float64)
            for index in range(REPEATS):
                existing = self.db.execute(
                    "SELECT 1 FROM confirmations WHERE candidate=? AND repeat=?", (rid, index)
                ).fetchone()
                if existing is None:
                    _, result = self.broker.score(candidate)
                    with self.db:
                        self.db.execute("INSERT INTO confirmations VALUES (?,?,?)",
                                        (rid, index, None if result is None else result["score"]))
            scores = [row[0] for row in self.db.execute(
                "SELECT score FROM confirmations WHERE candidate=? ORDER BY repeat", (rid,)
            ) if row[0] is not None]
            if len(scores) == REPEATS:
                finalist_results.append((float(np.median(scores)), rid, candidate, scores))
        if not finalist_results:
            raise RuntimeError("No finalist rendered twice")
        objective, trial, vector, scores = min(finalist_results, key=lambda row: (row[0], row[1]))
        learned_events = [json.loads(row[0]) for row in self.db.execute(
            "SELECT record FROM adaptation ORDER BY id"
        )]
        measured = [row for row in learned_events if row["route"] == "measured-single-and-pair-delta"]
        if self.extended and not any(row["actual_candidate_public_distance"] is not None
                                    for row in measured):
            raise RuntimeError("Run produced no measured-delta proposal with a real public score")
        atomic_json(self.work / "adaptation.json", {
            "target_access": "public WAV plus MIDI", "numeric_measured_deltas": measured,
            "residual_route_examples": [row for row in learned_events
                                        if row["route"] != "measured-single-and-pair-delta"][:24],
            "all_recorded_adaptations": len(learned_events),
        })
        preset = self.work / "candidate.vstpreset"
        atomic_bytes(preset, self.broker.seal(vector))
        atomic_json(self.work / "first.json", {
            "model": self.strategy, "candidate_sha256": file_digest(preset),
            "sealed_utc": utc(), "public_wav_sha256": self.target_wav_sha256,
            "public_midi_sha256": self.public_midi_sha256,
            "objective_renders": self.budget, "finalist_renders": FINALISTS * REPEATS,
            "target_scored": self.accepted, "public_confirmed_score": objective,
            "winning_trial": trial, "public_finalist_scores": scores,
            "adaptation_sha256": file_digest(self.work / "adaptation.json"),
            "synthetic_renders_new": self.training_attempts, "reused_real_synthetic_examples": self.bank_rows,
        })
        self.state("sealed")
        self.broker.request("quit")


def main():
    public, work, budget, strategy, seed, profile_raw, banks_raw, write_fd, read_fd = sys.argv[1:]
    public, work = Path(public), Path(work)
    with (work / "solver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (work / "first.json").exists():
            raise RuntimeError("A first submission already exists")
        probe(public, work)
        broker = Broker(int(write_fd), int(read_fd))
        search = PairSearch(
            broker, public, work, int(budget), strategy, int(seed),
            [Path(item) for item in json.loads(banks_raw)], json.loads(profile_raw),
        )
        if search.extended:
            search.load_bank()
        else:
            search.fit_model()
        search.search_pair()
        search.verify_and_seal()


if __name__ == "__main__":
    main()
