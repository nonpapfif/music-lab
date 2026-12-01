"""Fit reusable oscillator hypotheses from target-free, render-labelled bank snapshots."""

import io
import json
import sqlite3

import numpy as np

from schema import EXTENDED_KEYS

KNOBS = tuple(f"Osc1_Param{i}" for i in range(1, 4))
MATRICES = ((0, 1), (0, 2), (1, 2))
KNOB_INDICES = [EXTENDED_KEYS.index(key) for key in KNOBS]


def read_banks(paths, midi_sha256=None):
    by_context = {"fit": [], "register-gate": []}
    engines = None
    for bank in paths:
        with sqlite3.connect(bank.as_uri() + "?mode=ro&immutable=1", uri=True) as database:
            meta = json.loads(database.execute("SELECT json FROM metadata WHERE id=1").fetchone()[0])
            context = meta["context"]
            if context == "fit" and midi_sha256 and meta["midi_sha256"] != midi_sha256:
                raise RuntimeError("Model fit examples use incompatible MIDI")
            if tuple(meta["controls"]) != EXTENDED_KEYS:
                raise RuntimeError("Synthetic shards use incompatible editable domains")
            domain = meta["normalized_domains"]["Osc1_Type"]
            if engines is not None and domain != engines:
                raise RuntimeError("Synthetic shards disagree on canonical engine IDs")
            engines = domain
            rows = database.execute(
                "SELECT id,family,engine,vector,feature FROM examples WHERE feature IS NOT NULL"
            ).fetchall()
        for rid, family, engine, vector, audio in rows:
            by_context[context].append((
                f"{bank.parents[2].name}/{context}/{rid}", family, engine,
                np.frombuffer(vector, dtype=np.float64), np.frombuffer(audio, dtype=np.float32),
            ))
    return by_context, engines


def poly(knobs):
    return np.array([*knobs, *(knobs[left] * knobs[right] for left, right in MATRICES)])


def fit_context(data, engine):
    sweep = [row for row in data if row[2] == engine and row[1] in {
        "osc-single", "osc-pair", "osc-center",
    }]
    centers = [row[4] for row in sweep if row[1] == "osc-center"]
    if len(sweep) < 16 or not centers:
        return None
    baseline = np.mean(np.stack(centers), axis=0)
    inputs = np.stack([poly(row[3][KNOB_INDICES] - .5) for row in sweep])
    outputs = np.stack([row[4] - baseline for row in sweep])
    beta = np.linalg.solve(inputs.T @ inputs + np.eye(6) * .005, inputs.T @ outputs)
    return beta, [row[0] for row in sweep]


def fit_models(contexts, engines):
    designs = {}
    for engine, native in engines:
        main = fit_context(contexts["fit"], engine)
        register = fit_context(contexts["register-gate"], engine)
        if main is None:
            continue
        beta, examples = main
        if register is None:
            reliability, register_examples = np.ones(3), []
        else:
            probe_beta, register_examples = register
            normalized = []
            for matrix in (beta, probe_beta):
                energy = np.linalg.norm(matrix[:3], axis=1)
                normalized.append(energy / max(np.max(energy), 1e-8))
            fit_signal, gate_signal = normalized
            # Compare scale-free sensitivities, never vectors from dissimilar phrases.
            agreement = np.minimum(fit_signal, gate_signal) / np.maximum(
                np.maximum(fit_signal, gate_signal), .005
            )
            reliability = .22 + .78 * agreement
        designs[native] = beta, examples, reliability, register_examples
    if not designs:
        raise RuntimeError("No synthetic single/pair control regression could be trained")
    return designs


def encode_fit(designs):
    document = io.BytesIO()
    metadata = [{"native": key, "examples": row[1], "register_examples": row[3]}
                for key, row in designs.items()]
    np.savez_compressed(document, metadata=np.array(json.dumps(metadata)),
                        jacobians=np.stack([row[0] for row in designs.values()]),
                        reliability=np.stack([row[2] for row in designs.values()]))
    return document.getvalue()


def open_fit(path):
    with np.load(path, allow_pickle=False) as pack:
        items = json.loads(str(pack["metadata"]))
        betas, reliability = pack["jacobians"], pack["reliability"]
        return {row["native"]: (betas[i], row["examples"], reliability[i], row["register_examples"])
                for i, row in enumerate(items)}
