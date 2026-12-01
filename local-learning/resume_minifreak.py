"""Finish the interrupted MiniFreak bank without opening another round."""

import fcntl
import os
import sys
from pathlib import Path

DEPLOYMENT = Path("/Volumes/external/MiniFreak/continuous-blind-20261122T023035Z")
EXPECTED_ROUND = 674
EXPECTED_BANK = 1000675
SEAL = Path(__file__).resolve().parent / "state/minifreak-resume-seal.json"


def main():
    sys.path.insert(0, str(DEPLOYMENT / "runner"))
    from continuous import (
        build,
        default_profile,
        digest_model,
        extended_model,
        file_digest,
        frozen,
        load_model,
        read_json,
        status_writer,
        update_reservoir,
    )
    from service_admin import storage_ok, verified_deployment

    os.umask(0o077)
    verified_deployment(require_installed=True)
    if not storage_ok(DEPLOYMENT):
        raise RuntimeError("External storage is below the MiniFreak safety watermark")
    control = DEPLOYMENT / "runner"
    with (control / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = read_json(control / "generation-state.json")
        if ledger["synthetic_round"] != EXPECTED_ROUND or not ledger["pool_exhausted"]:
            raise RuntimeError("The saved MiniFreak checkpoint no longer matches this planned run")
        saved = read_json(control / "status.json")
        baseline = ledger["synthetic_model"]

        def verify_weights(reference):
            descriptor = load_model(reference)
            regressor = descriptor["regressor"]
            if file_digest(DEPLOYMENT / regressor["path"]) != regressor["sha256"]:
                raise RuntimeError("The sealed MiniFreak weights changed")

        def seal_candidate(candidate):
            verify_weights(baseline)
            verify_weights(candidate)
            frozen(SEAL, {"baseline": baseline, "candidate": candidate})

        expected_candidate = f"corpus-synthetic-only-{EXPECTED_BANK}"
        if (
            saved.get("stage") == "waiting_for_independent_holdout"
            and saved.get("candidate_id") == expected_candidate
            and saved.get("baseline_id") == ledger["synthetic_model"]["identifier"]
        ):
            if SEAL.exists():
                sealed = read_json(SEAL)
                if sealed["baseline"] != baseline or sealed["candidate"]["identifier"] != expected_candidate:
                    raise RuntimeError("The bounded MiniFreak model IDs changed")
                seal_candidate(sealed["candidate"])
            else:
                seal_candidate(digest_model(expected_candidate))
            return
        record = status_writer(control / "status.json", "bounded-bank-resume", {
            "generation": ledger["next_generation"], "revision": EXPECTED_BANK,
        })

        def progress(snapshot):
            record({**snapshot, "stage": "resuming_saved_bank"})

        try:
            verify_weights(baseline)
            if not storage_ok(DEPLOYMENT):
                raise RuntimeError("External storage is below the MiniFreak safety watermark")
            bank = build(EXPECTED_BANK, progress)
            record({"stage": "fitting_candidate", "state": "running"})
            candidate = extended_model(
                EXPECTED_BANK, build(0), update_reservoir(ledger["rolling_corpus"], bank),
                default_profile(EXPECTED_BANK), "synthetic-only",
            )
            seal_candidate(candidate)
            record({"stage": "waiting_for_independent_holdout", "state": "blocked",
                    "baseline_id": baseline["identifier"], "candidate_id": candidate["identifier"]})
        except Exception as error:
            record({"stage": "bounded_resume_failed", "state": "failed",
                    "error_type": type(error).__name__})
            raise


if __name__ == "__main__":
    main()
