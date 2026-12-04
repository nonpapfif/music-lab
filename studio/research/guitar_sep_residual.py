"""Round 3 family 3: SW Fixed guitar re-separated from the mixture minus other stems."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from research.guitar_sep_live import (
    TEST_COHORTS,
    TUNING,
    Case,
    Estimator,
    cases,
    report,
    score_case,
)
from research.live_round2 import (
    MEGA,
    MEGA_TARGETS,
    METRICS,
    SW_ID,
    SW_TARGETS,
    paired,
    write_input,
)
from research.separation_benchmark import Audio, dump, read_audio, render_worker
from stem_separation.registry import PACKAGED_REGISTRY, read_models
from stem_separation.runtime import assets_root, file_sha256
from stem_separation.separation_model_worker import model_sha256

FULL_ID = "sw-full"
FULL_TARGETS = ["vocals", "drums", "bass", "guitar", "piano", "other"]
SOURCE_STEMS = {"sw": SW_TARGETS, "mega": MEGA_TARGETS, FULL_ID: FULL_TARGETS}
GUITAR_STEMS = {"guitar", "acoustic-guitar", "electric-guitar"}
MAX_VARIANTS = 3
VALIDATION_TRACKS = 8
# One track renders up to four SW passes; keep room for it and an orderly lock release.
TRACK_MARGIN_SECONDS = 300


@dataclass(frozen=True)
class Component:
    source: str
    stem: str
    scale: float


def parse_variants(data: dict[str, Any]) -> dict[str, list[Component]]:
    """Validate the predeclared residual definitions."""
    variants = data["variants"]
    if not 0 < len(variants) <= MAX_VARIANTS:
        raise ValueError(f"Declare between 1 and {MAX_VARIANTS} residual variants")
    result = {}
    for name, spec in variants.items():
        parts = [
            Component(item["source"], item["stem"], float(item["scale"]))
            for item in spec["subtract"]
        ]
        if not parts:
            raise ValueError(f"Variant subtracts nothing: {name}")
        for part in parts:
            if part.stem not in SOURCE_STEMS.get(part.source, []):
                raise ValueError(f"Unavailable component in {name}: {part.source}/{part.stem}")
            if part.stem in GUITAR_STEMS:
                raise ValueError(f"Variant subtracts a guitar stem: {name}")
            if not 0 < part.scale <= 1:
                raise ValueError(f"Scale outside (0, 1] in {name}")
        if len({(part.source, part.stem) for part in parts}) != len(parts):
            raise ValueError(f"Repeated component in {name}")
        result[name] = parts
    return result


def residual(mixture: Audio, components: list[tuple[Audio, float]]) -> Audio:
    result = mixture.copy()
    for data, scale in components:
        if data.shape != mixture.shape:
            raise ValueError("Residual component shape differs from the mixture")
        result -= scale * data
    return result


def run_dir(output: Path, case: Case) -> Path:
    return output / "runs" / case.split / case.track


def retained(case: Case, model: str, stem: str) -> Path:
    """Return a retained raw stem after checking its input and output hashes."""
    folder = case.runs / model
    manifest = json.loads((folder / "raw-manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["input_sha256"] != file_sha256(case.mixture):
        raise ValueError(f"Retained {model} run does not belong to {case.mixture}")
    path = folder / f"{stem}.wav"
    if json.loads((folder / "raw-files.json").read_text())[stem] != file_sha256(path):
        raise ValueError(f"Retained stem hash differs: {path}")
    return path


def component_path(
    case: Case, folder: Path, part: Component, python: Path, sw_model: dict[str, Any]
) -> Path:
    if part.source == "sw":
        return retained(case, SW_ID, part.stem)
    if part.source == "mega":
        return retained(case, MEGA, part.stem)
    return render_worker(case.mixture, folder / FULL_ID, python, sw_model, FULL_TARGETS)[part.stem]


def render_case(
    case: Case,
    output: Path,
    variants: dict[str, list[Component]],
    python: Path,
    sw_model: dict[str, Any],
) -> None:
    folder = run_dir(output, case)
    frames = case.frames
    mixture = read_audio(case.mixture, frames)
    for name, parts in variants.items():
        target = folder / name
        receipt = target / "receipt.json"
        if receipt.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        paths = [component_path(case, folder, part, python, sw_model) for part in parts]
        data = residual(
            mixture,
            [
                (read_audio(path, frames), part.scale)
                for path, part in zip(paths, parts, strict=True)
            ],
        )
        source = target / "residual.wav"
        write_input(source, data)
        guitar = render_worker(source, target / "sw", python, sw_model, ["guitar"])["guitar"]
        dump(
            receipt,
            {
                "cohort": case.cohort,
                "split": case.split,
                "track": case.track,
                "variant": name,
                "mixture": str(case.mixture),
                "mixture_sha256": file_sha256(case.mixture),
                "components": [
                    {
                        "source": part.source,
                        "stem": part.stem,
                        "scale": part.scale,
                        "path": str(path),
                        "sha256": file_sha256(path),
                    }
                    for path, part in zip(paths, parts, strict=True)
                ],
                "residual": str(source),
                "residual_sha256": file_sha256(source),
                "model_id": SW_ID,
                "model_sha256": model_sha256(sw_model),
                "output": str(guitar),
                "output_sha256": file_sha256(guitar),
                "delivery": "research.live_round2.delivered applied at scoring",
            },
        )
        print("RENDERED", case.track, name, flush=True)


def estimator(output: Path, name: str) -> Estimator:
    """Read the residual guitar render and check it against its receipt."""

    def estimate(case: Case, mixture: Audio, sw: dict[str, Audio], mega: dict[str, Audio]) -> Audio:
        record = json.loads((run_dir(output, case) / name / "receipt.json").read_text())
        path = Path(record["output"])
        if record["mixture_sha256"] != file_sha256(case.mixture):
            raise ValueError(f"Residual run belongs to another mixture: {case.track}")
        if record["output_sha256"] != file_sha256(path):
            raise ValueError(f"Residual output hash differs: {path}")
        return read_audio(path, len(mixture))

    return estimate


def eligible(summary: dict[str, Any]) -> bool:
    return (
        summary["sdr_db"]["n"] == VALIDATION_TRACKS
        and summary["sdr_db"]["mean_delta_db"] >= 0
        and summary["si_sdr_db"]["mean_delta_db"] >= 0
    )


def combined(summary: dict[str, Any]) -> float:
    return float((summary["sdr_db"]["mean_delta_db"] + summary["si_sdr_db"]["mean_delta_db"]) / 2)


def select(summaries: dict[str, dict[str, Any]]) -> str | None:
    """FROZEN.md rule: both mean deltas >= 0, then the highest mean of their average."""
    names = [name for name, summary in summaries.items() if eligible(summary)]
    return max(names, key=lambda name: combined(summaries[name]), default=None)


def load_selected(output: Path) -> str:
    path = output / "selected-residual.json"
    digest = (output / "selected-residual.sha256").read_text().split()[0]
    if file_sha256(path) != digest:
        raise ValueError("Frozen residual selection hash differs")
    selected = json.loads(path.read_text())["selected"]
    if selected is None:
        raise ValueError("No residual variant passed validation; the family is not tested")
    return str(selected)


def groups(split: str) -> tuple[tuple[str, str], ...]:
    return TUNING if split == "validation" else TEST_COHORTS


def chosen_variants(output: Path, split: str) -> tuple[dict[str, Any], dict[str, list[Component]]]:
    declared = json.loads((output / "residual-variants.json").read_text())
    variants = parse_variants(declared)
    if split == "test":
        name = load_selected(output)
        variants = {name: variants[name]}
    return declared, variants


def render(root: Path, output: Path, split: str, minutes: float) -> None:
    # The caller owns the shared sep.lock and checks the queue before starting.
    _, variants = chosen_variants(output, split)
    rows = cases(root, groups(split))
    if split == "validation" and len(rows) != VALIDATION_TRACKS:
        raise ValueError("Unexpected validation size")
    sw_model = {model["id"]: model for model in read_models(PACKAGED_REGISTRY)}[SW_ID]
    python = assets_root() / "environments/msst/bin/python"
    deadline = time.monotonic() + 60 * minutes
    for case in rows:
        if all((run_dir(output, case) / name / "receipt.json").exists() for name in variants):
            continue
        if time.monotonic() + TRACK_MARGIN_SECONDS >= deadline:
            print("BATCH TIME LIMIT; remaining tracks deferred", flush=True)
            return
        render_case(case, output, variants, python, sw_model)
    print("RENDER COMPLETE", split, flush=True)


def score_validation(root: Path, output: Path) -> str | None:
    declared, variants = chosen_variants(output, "validation")
    rows = cases(root, TUNING)
    scored = {
        name: [score_case(case, name, estimator(output, name)) for case in rows]
        for name in variants
    }
    summaries = {
        name: {metric: paired(items, "guitar", name, metric) for metric in METRICS}
        for name, items in scored.items()
    }
    selected = select(summaries)
    dump(
        output / "validation-residual.json",
        {
            "variants_sha256": file_sha256(output / "residual-variants.json"),
            "baseline": "round2 sw recomputed with score(); matches scores.json within 1e-6 dB",
            "rows": scored,
            "summaries": summaries,
            "mean_combined_delta_db": {name: combined(item) for name, item in summaries.items()},
            "eligible": {name: eligible(item) for name, item in summaries.items()},
        },
    )
    path = output / "selected-residual.json"
    dump(
        path,
        {
            "family": "residual re-separation",
            "selected": selected,
            "definition": declared["variants"][selected] if selected else None,
            "variants_sha256": file_sha256(output / "residual-variants.json"),
            "validation_sha256": file_sha256(output / "validation-residual.json"),
            "selection_rule": declared["selection_rule"],
        },
    )
    (output / "selected-residual.sha256").write_text(f"{file_sha256(path)}  {path.name}\n")
    return selected


def score_test(root: Path, output: Path) -> dict[str, Any]:
    name = load_selected(output)
    rows = [score_case(case, name, estimator(output, name)) for case in cases(root, TEST_COHORTS)]
    result = report(rows, name)
    result["selected_residual_sha256"] = file_sha256(output / "selected-residual.json")
    result["rows"] = rows
    dump(output / "test-residual.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "score"))
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--root", type=Path, required=True, help="separation-sdr folder")
    parser.add_argument("--output", type=Path, required=True, help="guitar-sep-live folder")
    parser.add_argument("--minutes", type=float, default=50)
    args = parser.parse_args()
    if args.command == "render":
        if not os.environ.get("MCOPY_ASSETS_ROOT"):
            raise ValueError("Set MCOPY_ASSETS_ROOT to the installed model directory")
        render(args.root, args.output, args.split, args.minutes)
    elif args.split == "validation":
        print("SELECTED", score_validation(args.root, args.output), flush=True)
    else:
        print("TEST GATE", score_test(args.root, args.output)["gate"], flush=True)


if __name__ == "__main__":
    main()
