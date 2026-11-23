"""Prepare an anonymous comparison and evaluate first submissions after both seal."""

import json
import os
import sqlite3
import subprocess

from policy import BASE, PYTHON, ROOT, VENDOR, clauses, paths_with_aliases
from processes import ENV, SANDBOX, isolated_worker

from core import atomic_bytes, file_digest, read_json

SIDES = ("incumbent", "challenger")


def trusted_stage(case, operation, *options):
    case.mkdir(mode=0o700, parents=True, exist_ok=True)
    denied = [ROOT.parent, VENDOR]
    allow = clauses("allow", "file-write*", "subpath", [case])
    protect = clauses("deny", "file-write*", "subpath", [case / side / "sealed" for side in SIDES])
    policy = BASE + clauses("deny", "file-write*", "subpath", paths_with_aliases(denied))
    policy += allow + protect
    profile = case / f"trusted-{operation}.sb"
    atomic_bytes(profile, policy.encode())
    with (case / "a.log").open("ab") as log:
        result = subprocess.run(
            [SANDBOX, "-f", str(profile), str(PYTHON), "-I", "-B", "-u",
             str(ROOT / "a/organizer.py"), operation, str(case), *options],
            cwd="/", env=ENV, stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=1200,
        )
    if operation == "prepare" and result.returncode == 35:
        return False
    if result.returncode:
        raise RuntimeError(f"Trusted {operation} failed, see {case / 'a.log'}")
    return True


def verify_first(case, side, folder, budget):
    entry = read_json(folder / "first.json")
    if entry["objective_renders"] != budget or entry["finalist_renders"] != 6:
        raise RuntimeError("First submission did not use the frozen budget")
    checks = (
        (folder / "candidate.vstpreset", "candidate_sha256"),
        (folder / "adaptation.json", "adaptation_sha256"),
        (case / "public/reference.wav", "public_wav_sha256"),
        (case / "public/public.mid", "public_midi_sha256"),
    )
    if any(file_digest(path) != entry[key] for path, key in checks):
        raise RuntimeError("Sealed artifact or public inputs have changed")
    trials = case / side / "work/trials.sqlite3"
    with sqlite3.connect(trials.as_uri() + "?mode=ro", uri=True) as db:
        proposals, scored = db.execute("SELECT count(*),count(metric) FROM trials").fetchone()
        confirmations = db.execute("SELECT count(*) FROM confirmations").fetchone()[0]
    if proposals + confirmations != budget or confirmations != 6 or scored != entry["target_scored"]:
        raise RuntimeError("The audited real comparison count differed from the first seal")
    return entry


def freeze(case, side, budget):
    root = case / side
    sealed = root / "sealed"
    if sealed.is_dir():
        return verify_first(case, side, sealed, budget)
    work = root / "work"
    verify_first(case, side, work, budget)
    stage = root / ".pending-seal"
    stage.mkdir(mode=0o700, exist_ok=True)
    for name in ("first.json", "candidate.vstpreset", "adaptation.json"):
        atomic_bytes(stage / name, (work / name).read_bytes())
        (stage / name).chmod(0o400)
    verify_first(case, side, stage, budget)
    os.rename(stage, sealed)
    sealed.chmod(0o500)
    return verify_first(case, side, sealed, budget)


def bank_files(model):
    paths = []
    for shard in model["banks"]:
        path = (ROOT / shard["database"]).resolve(strict=True)
        if not path.is_relative_to(ROOT / "datasets") or file_digest(path) != shard["sha256"]:
            raise RuntimeError("A frozen model training shard changed")
        paths.append(path)
    return tuple(paths)


def case_run(case, budget, seed, models, callback):
    for side in SIDES:
        (case / side / "work").mkdir(mode=0o700, parents=True, exist_ok=True)
    for side in SIDES:
        root = case / side
        work = root / "work"
        model = models[side]
        if not (root / "sealed").is_dir() and not (work / "first.json").is_file():
            banks = bank_files(model)
            mode = "legacy" if model["model_strategy"] == "old" else "extended"
            profile = dict(model["profile"])
            allowed = list(banks)
            if model.get("regressor") is not None:
                artifact = model["regressor"]
                path = (ROOT / artifact["path"]).resolve(strict=True)
                if not path.is_relative_to(ROOT / "models") or file_digest(path) != artifact["sha256"]:
                    raise RuntimeError("Reused frozen regressor failed the digest check")
                profile["regressor"] = {**artifact, "path": str(path)}
                allowed.append(path)
            isolated_worker("paired.py", case / "public", work, mode, (
                budget, model["model_strategy"], seed, json.dumps(profile),
                json.dumps([str(path) for path in banks]),
            ), bank=tuple(allowed), has_target=True,
                progress=lambda state, phase=side: callback({
                    **state, "stage": "paired_render", "case": case.name, "side": phase,
                }))
        freeze(case, side, budget)
    result = case / "results/result.json"
    if not result.is_file():
        callback({"stage": "heldout_evaluation", "case": case.name})
        trusted_stage(case, "evaluate")
    return read_json(result)
