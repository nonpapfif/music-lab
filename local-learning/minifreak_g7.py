"""Resume the frozen MiniFreak generation with independently sourced factory input."""

import fcntl
import os
import secrets
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/Volumes/external/MiniFreak/continuous-blind-20261122T023035Z")
PACKAGE_ROOT = ROOT.parent / "factory-source-5.1.1"
FACTORY = (
    PACKAGE_ROOT
    / "payload/tmp/com.arturia.installer.staging/Presets/MiniFreak V/Factory"
    / "MiniFreak 49"
)
GENERATION = ROOT / "generations/g-0007"
CONTROL = ROOT / "runner"
LABEL = "local.music-learning.minifreak-g7"
NEURAL_LABEL = "com.elsholtzia.neural-artist-preset-study"
NEURAL_STATE = Path.home() / "Music/neural-preset-lab/state"
NEURAL_READY = NEURAL_STATE / "knobs-ready"
NEURAL_PAUSED = NEURAL_STATE / "knobs-ready.paused-for-minifreak-g7"


def prepare_factory_case(case):
    import numpy as np
    from core import (
        MIN_PEAK,
        Preset,
        atomic_bytes,
        atomic_json,
        current_init,
        file_digest,
        float_wav,
        load_midi,
        native_data,
        raw_plugin,
        wrap_vstpreset,
    )
    from organizer import (
        eligible,
        family_identity,
        parameter_definitions,
        previous_cases,
        publish_prepared,
        same_family,
        trusted_render,
    )

    if (case / "private/truth.json").is_file():
        raise RuntimeError(
            "Existing private truth must use the original verification path"
        )
    if case != GENERATION / "cases/case-12":
        raise ValueError("The supplemental factory source is designated for g7 case 12")
    package = PACKAGE_ROOT / "arturia-minifreak-v-5.1.1.pkg"
    source_index = read_source_index()
    if file_digest(package) != source_index["package_sha256"]:
        raise RuntimeError("Factory installer hash changed")
    definitions = parameter_definitions()
    used = previous_cases(definitions)
    private, public = case / "private", case / "public"
    hidden = load_midi(private / "heldout.mid")
    visible = load_midi(public / "public.mid")
    plugin = raw_plugin()
    current_init(plugin)
    template = bytes(plugin.preset_data)
    del plugin
    options = []
    for name, digest in source_index["pluck_sources"].items():
        source = (FACTORY / name).resolve(strict=True)
        if source.parent != FACTORY or file_digest(source) != digest:
            raise RuntimeError("Extracted factory preset changed")
        state = Preset.parse(native_data(source))
        identity = family_identity(state, {"name": state.name}, definitions)
        if not eligible(state, definitions) or any(
            same_family(identity, item) for item in used
        ):
            continue
        options.append((source, state, identity))
    secrets.SystemRandom().shuffle(options)
    for source, state, identity in options:
        vst = wrap_vstpreset(state.data, template)
        public_audio, reopened = trusted_render(vst, visible)
        hidden_audio, reopened_hidden = trusted_render(vst, hidden)
        matches = all(
            restored.name == state.name
            and all(
                abs(restored.values.get(key, 0.0) - value) <= 2e-4
                for key, value in state.values.items()
            )
            for restored in (reopened, reopened_hidden)
        )
        if not matches or float(np.max(np.abs(public_audio))) < MIN_PEAK:
            continue
        atomic_bytes(private / "reference.native", state.data)
        float_wav(public / "reference.wav", public_audio)
        float_wav(private / "heldout.wav", hidden_audio)
        truth = {
            "category": "pluck",
            "split": "evaluation",
            "name": state.name,
            "family_identity": identity,
            "prior_lineages_checked": len(used),
            "factory_source": str(source),
            "factory_package_sha256": source_index["package_sha256"],
            "bank": "MiniFreak 49",
            "factory_subtype": "Plucked Keys",
            "factory_file_sha256": file_digest(source),
            "native_sha256": file_digest(private / "reference.native"),
            "public_wav_sha256": file_digest(public / "reference.wav"),
            "public_midi_sha256": file_digest(public / "public.mid"),
            "hidden_wav_sha256": file_digest(private / "heldout.wav"),
            "hidden_midi_sha256": file_digest(private / "heldout.mid"),
        }
        atomic_json(private / "truth.json", truth)
        publish_prepared(case, truth)
        return
    raise RuntimeError(
        "No independent supplemental factory pluck passed native render read-back"
    )


def read_source_index():
    from core import read_json

    return read_json(PACKAGE_ROOT / "signed-source-index.json")


@contextmanager
def neural_checkpoint(record):
    from core import read_json

    if NEURAL_READY.exists() and NEURAL_PAUSED.exists():
        raise RuntimeError("Conflicting Neural readiness markers")
    if NEURAL_READY.exists():
        NEURAL_READY.rename(NEURAL_PAUSED)
    try:
        limit = time.monotonic() + 1800
        while True:
            status = subprocess.run(
                ["/bin/launchctl", "print", f"gui/{os.getuid()}/{NEURAL_LABEL}"],
                check=False,
                capture_output=True,
                text=True,
                timeout=4,
            )
            if status.returncode != 0 and "Could not find service" in status.stderr:
                break
            if status.returncode != 0:
                raise RuntimeError("Neural launch status could not be verified")
            if "\n\tpid = " not in status.stdout:
                break
            progress = read_json(NEURAL_STATE / "progress.json")
            if progress["phase"] in (
                "waiting_for_knob_worker",
                "complete",
                "finished_with_exceptions",
            ):
                break
            if time.monotonic() >= limit:
                raise TimeoutError(
                    "Neural did not finish the current render before the handoff deadline"
                )
            record({"stage": "waiting_for_neural_checkpoint", "state": "running"})
            time.sleep(5)
        yield
    finally:
        if NEURAL_PAUSED.exists() and not NEURAL_READY.exists():
            NEURAL_PAUSED.rename(NEURAL_READY)


def finish_on_term(_signum, _frame):
    raise SystemExit(143)


def resume_generation():
    from cases import trusted_stage
    from continuous import (
        frozen,
        load_plan,
        prepare_plan,
        status_writer,
        verify_pilot,
        wait_for_storage,
    )
    from core import file_digest, read_json
    from service_admin import verified_deployment

    digest, _ = verified_deployment(require_installed=True)
    verify_pilot()
    ledger = CONTROL / "generation-state.json"
    state = read_json(ledger)
    if state["next_generation"] > 7 and (GENERATION / "decision.json").is_file():
        return
    if state["next_generation"] != 7:
        raise RuntimeError(
            "This bounded controller requires the saved generation 7 checkpoint"
        )
    incumbent = state["champion"]
    record = status_writer(
        CONTROL / "status.json",
        "bounded-formal-resume",
        {
            "generation": 7,
            "champion": incumbent,
        },
    )

    def out(snapshot):
        results = list((GENERATION / "cases").glob("*/results/result.json"))
        record(
            {
                **snapshot,
                "formal_cases_processed": len(results),
                "formal_cases_total": 12,
            }
        )

    def storage():
        wait_for_storage(out)

    storage()
    plan = load_plan(GENERATION, "production", 2)
    expected = [row for row in plan if row["case"] == "case-12"]
    if len(expected) != 1 or (expected[0]["role"], expected[0]["split"]) != (
        "pluck",
        "evaluation",
    ):
        raise RuntimeError("Saved plan does not designate case 12 as held-out pluck")
    cases = GENERATION / "cases"
    last = cases / "case-12"
    if not (last / "prepared.json").exists():
        out({"stage": "preparing_new_blind_case", "case": last.name})
        if not (last / "private/truth.json").exists():
            prepare_factory_case(last)
        trusted_stage(last, "prepare", "pluck", "evaluation")
    if not prepare_plan(cases, plan, out, storage):
        raise RuntimeError("A formally planned case still lacks an independent target")
    frozen(
        GENERATION / "bounded-resume.json",
        {
            "deployment_digest": digest,
            "protocol": "Existing production methods; signed supplemental factory input; one generation",
            "supplemental_case": last.name,
            "source_index_sha256": file_digest(
                PACKAGE_ROOT / "signed-source-index.json"
            ),
            "controller_sha256": file_digest(Path(__file__).resolve()),
        },
    )
    with neural_checkpoint(out):
        evaluate_generation(out, storage, state, incumbent, cases, plan, ledger)


def evaluate_generation(out, storage, state, incumbent, cases, plan, ledger):
    from continuous import (
        MIN_ABSOLUTE_GAIN,
        PRODUCTION_BUDGET,
        WIN_THRESHOLD,
        build,
        compare,
        default_profile,
        extended_model,
        frozen,
        promotion_decision,
        tuning_from_development,
        update_reservoir,
    )
    from core import atomic_json, file_digest

    out({"stage": "formal_development"})
    base = build(0)
    shard = build(7)
    rolling = update_reservoir(state["rolling_corpus"], shard)
    dev = [item for item in plan if item["split"] == "development"]
    heldout = [item for item in plan if item["split"] == "evaluation"]
    model = extended_model(7, base, rolling, default_profile(7), "development")
    dev_scores = compare(
        cases,
        dev,
        {"incumbent": incumbent, "challenger": model},
        PRODUCTION_BUDGET,
        out,
        storage,
    )
    profile, learning = tuning_from_development(cases, dev_scores, 7)
    challenger = extended_model(7, base, rolling, profile, "evaluation")
    models = {"incumbent": incumbent, "challenger": challenger}
    frozen(
        GENERATION / "frozen-evaluation.json",
        {
            "paired_render_budget": PRODUCTION_BUDGET,
            "cases": [item["case"] for item in heldout],
            "models": models,
            "selection_already_fixed": True,
            "public_development_learning": learning,
            "prepared_input_record_hashes": {
                item["case"]: file_digest(cases / item["case"] / "prepared.json")
                for item in heldout
            },
            "criteria": {
                "minimum_wins": WIN_THRESHOLD,
                "minimum_median": MIN_ABSOLUTE_GAIN,
            },
        },
    )
    result = compare(cases, heldout, models, PRODUCTION_BUDGET, out, storage)
    decision = promotion_decision(result)
    champion = challenger if decision["promoted"] else incumbent
    frozen(
        GENERATION / "decision.json",
        {
            **decision,
            **models,
            "champion": champion,
        },
    )
    atomic_json(
        ledger,
        {
            **state,
            "next_generation": 8,
            "champion": champion,
            "rolling_corpus": rolling,
        },
    )
    out({"stage": "generation_decided", **decision, "champion": champion})


def main():
    sys.path[:0] = [str(ROOT / directory) for directory in ("runner", "a", "shared")]
    from continuous import status_writer

    os.umask(0o077)
    signal.signal(signal.SIGTERM, finish_on_term)
    with (CONTROL / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            resume_generation()
        except Exception as error:
            status_writer(
                CONTROL / "status.json", "bounded-formal-resume", {"generation": 7}
            )(
                {
                    "stage": "formal_resume_failed",
                    "state": "failed",
                    "error_type": type(error).__name__,
                }
            )
            raise


if __name__ == "__main__":
    main()
