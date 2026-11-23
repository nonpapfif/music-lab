"""Render reusable oscillator sweeps and broadband Init variants in one MIDI context."""

import fcntl
import hashlib
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

BIN = Path(__file__).resolve().parent
sys.path[:0] = [str(BIN), str(BIN.parent / "shared")]

from bank_protocol import VERSION
from channel import Broker
from core import atomic_json, file_digest
from schema import EXTENDED_KEYS

CONTROLS = ("Osc1_Param1", "Osc1_Param2", "Osc1_Param3")
LEVELS = (0.2, 0.5, 0.8)
PAIR_LEVELS = (0.2, 0.8)
COORDINATES = {key: index for index, key in enumerate(EXTENDED_KEYS)}


def sample_specs(rank):
    center = (0.5, 0.5, 0.5)
    yield "osc-center", center
    span = 0.30 if rank == 0 else 0.12 + 0.11 * (rank % 17) / 16
    levels = LEVELS if rank == 0 else (.5 - span, .5, .5 + span)
    pair_levels = PAIR_LEVELS if rank == 0 else (.5 - span, .5 + span)
    for dimension, level in itertools.product(range(3), levels):
        if level != 0.5:
            values = list(center)
            values[dimension] = level
            yield "osc-single", values
    for dimensions in itertools.combinations(range(3), 2):
        for levels in itertools.product(pair_levels, repeat=2):
            values = list(center)
            for coordinate, level in zip(dimensions, levels, strict=True):
                values[coordinate] = level
            yield "osc-pair", values


def vector_sweep(base, engine, knobs):
    vector = base.copy()
    vector[COORDINATES["Osc1_Type"]] = engine
    for control, level in zip(CONTROLS, knobs, strict=True):
        vector[COORDINATES[control]] = level
    for name, value in {
        "Osc2_Volume": 0, "Osc1_Volume": 1, "Vcf_Cutoff": 1, "Vcf_Resonance": 0,
        "Vcf_EnvAmount": .5, "Env_Attack": 0, "Env_Release": .12,
        "Env_Sustain": .78, "FX1_Enable": 0, "FX2_Enable": 0, "FX3_Enable": 0,
        "Osc_Freerun": 0, "Gen_UnisonOn": 0, "Mx_Dot_11": .5,
    }.items():
        vector[COORDINATES[name]] = value
    return vector


def randomized(base, domains, rng, rank, counter):
    vector = base.copy()
    # Increase the emphasis on wide or slow modulation as later banks diversify.
    for key in EXTENDED_KEYS:
        index = COORDINATES[key]
        if key in domains:
            choices = [entry[1] for entry in domains[key]]
            if key.endswith("_Enable"):
                vector[index] = float(rng.random() < 0.32)
            elif key.endswith("CoarseTune"):
                vector[index] = rng.choice(choices) if rng.random() < 0.27 else 0.5
            elif key == "Osc1_Type":
                vector[index] = choices[counter % len(choices)]
            else:
                vector[index] = rng.choice(choices)
        elif key.endswith("FineTune"):
            vector[index] = rng.uniform(.44, .56)
        elif key == "Mx_Dot_11":
            span = min(.45, .24 + .045 * rank)
            vector[index] = rng.uniform(.5 - span, .5 + span) if rng.random() < .55 else .5
        elif key == "Osc1_Volume":
            vector[index] = rng.uniform(.55, 1.0)
        elif key in ("Env_Attack", "Vcf_Resonance", "Osc_Glide", "Osc1_Opt1", "Osc2_Opt1"):
            vector[index] = rng.random() ** 2.5
        else:
            vector[index] = rng.random()
    if rng.random() < 0.48:
        vector[COORDINATES["Osc2_Volume"]] = 0
    return np.round(vector, 8)


def recipes(info, rank, context, count):
    base = np.asarray(info["baseline"], dtype=np.float64)
    engines = info["domain"]["Osc1_Type"]
    subset = engines if rank == 0 else [
        engines[(rank * 4 + offset) % len(engines)] for offset in range(4)
    ]
    for family, knobs in sample_specs(rank):
        for engine_name, engine in subset:
            yield family, engine_name, vector_sweep(base, engine, knobs)
    seed = int.from_bytes(hashlib.sha256(f"{VERSION}/{rank}/{context}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    for index in range(count):
        vector = randomized(base, info["domain"], rng, rank, index)
        yield "joint-random", engines[index % len(engines)][0], vector


def collect(broker, public, work, rank, context, limit):
    if tuple(broker.info["keys"]) != EXTENDED_KEYS:
        raise RuntimeError("Synthetic collector requires the extended editable domain")
    metadata = {
        "prototype": VERSION, "revision": rank, "context": context,
        "midi_sha256": file_digest(public / "public.mid"),
        "controls": broker.info["keys"], "normalized_domains": broker.info["domain"],
        "joint_examples_requested": limit,
    }
    connection = sqlite3.connect(work / "features.sqlite3")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, json TEXT)")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS examples (
        id INTEGER PRIMARY KEY, family TEXT, engine TEXT, vector BLOB, feature BLOB
        )"""
    )
    existing = connection.execute("SELECT json FROM metadata WHERE id=1").fetchone()
    if existing is not None and json.loads(existing[0]) != metadata:
        raise RuntimeError("A partial synthetic bank changed MIDI, controls or recipe")
    connection.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (json.dumps(metadata),))
    connection.commit()
    started = connection.execute("SELECT count(*) FROM examples").fetchone()[0]
    stream = recipes(broker.info, rank, context, limit)
    for index, (family, engine, vector) in enumerate(stream):
        if index < started:
            continue
        embedding = broker.measure(vector)
        vector = vector.astype(np.float64, copy=False)
        connection.execute(
            "INSERT INTO examples VALUES (?,?,?,?,?)",
            (index, family, engine, vector.tobytes(),
             embedding.tobytes() if embedding is not None else None),
        )
        if index % 12 == 11:
            connection.commit()
            update_progress(connection, work, metadata, "collecting")
    connection.commit()
    update_progress(connection, work, metadata, "complete")
    connection.close()
    broker.request("quit")


def update_progress(connection, work, metadata, state):
    counts = dict(connection.execute("SELECT family,count(feature) FROM examples GROUP BY family"))
    attempts = connection.execute("SELECT count(*) FROM examples").fetchone()[0]
    atomic_json(work / "status.json", {
        **metadata, "state": state, "attempted": attempts,
        "usable_real_vst_renders": sum(counts.values()), "examples_by_family": counts,
    })


if __name__ == "__main__":
    public, work, rank, context, limit, write_fd, read_fd = sys.argv[1:]
    with (Path(work) / "collector.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        broker = Broker(int(write_fd), int(read_fd))
        collect(broker, Path(public), Path(work), int(rank), context, int(limit))
