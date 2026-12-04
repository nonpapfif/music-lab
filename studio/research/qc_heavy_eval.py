"""Tune on public DI renders, validate on other performances, then score frozen QC once."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from acoustic.media import decode
from acoustic.note_model import BasicPitch, NoteSpan
from research.qc_heavy_decode import Decoder, Route, baseline, candidate, fit_route, route_features
from research.real_guitar_gt import digest, score
from research.real_guitar_gt_report import HIGH, paired_stats

Record = dict[str, Any]
KEYS = ("onset_pitch_f1", "onset_offset_f1")
REAL_DIGEST = "aa512bff3a06855e6c4702744ad2a0ab4d7c26cc4057b434e80212ce910947b6"


def write(path: Path, data: Any) -> None:
    with path.open("x") as f:
        json.dump(data, f, indent=2)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def fast_score(reference: list[Record], notes: list[NoteSpan]) -> tuple[float, float]:
    """Vectorized cardinality-equivalent onset/offset F1 for tuning only."""
    if not reference or not notes:
        return 0.0, 0.0
    r = np.asarray([(n["start"], n["end"], n["pitch"]) for n in reference])
    e = np.asarray([(n.start, n.end, n.pitch) for n in notes])
    dt = np.abs(r[:, None, 0] - e[None, :, 0])
    same = (dt <= 0.05) & (np.abs(r[:, None, 2] - e[None, :, 2]) <= 0.5)
    release = np.abs(r[:, None, 1] - e[None, :, 1])
    off = same & (release <= np.maximum(0.05, 0.2 * (r[:, 1] - r[:, 0]))[:, None])

    def f1(mask: np.ndarray) -> float:
        a, b = linear_sum_assignment(np.where(mask, dt, 1e6))
        return float(2 * mask[a, b].sum() / (len(r) + len(e)))

    return f1(same), f1(off)


def cache(root: Path, rows: list[Record], split: str) -> None:
    model = BasicPitch()
    dest = root / split
    dest.mkdir(exist_ok=False)
    for item in rows:
        path = Path(item["source"])
        if digest(path) != item["source_sha256"]:
            raise ValueError(f"Source mismatch: {item['id']}")
        if "label" in item and digest(Path(item["label"])) != item["label_sha256"]:
            raise ValueError(f"Label mismatch: {item['id']}")
        audio = decode(path)
        a, b, step = model._activations(audio)
        features = route_features(audio)
        notes = baseline(model, audio, a, b, step)
        np.savez_compressed(
            dest / (item["id"] + ".npz"),
            activity=a,
            attacks=b,
            step=step,
            samples=len(audio),
            features=features,
        )
        write(dest / (item["id"] + ".json"), [asdict(n) for n in notes])
        print(split, item["id"], len(notes), flush=True)


def load(root: Path, row: Record, split: str) -> tuple[Record, list[NoteSpan]]:
    path = root / split / row["id"]
    with np.load(path.with_suffix(".npz")) as data:
        arrays = dict(data)
    return arrays, [NoteSpan(**n) for n in read(path.with_suffix(".json"))]


def predict(data: Record, decoder: Decoder) -> list[NoteSpan]:
    return candidate(
        data["activity"], data["attacks"], int(data["samples"]), float(data["step"]), decoder
    )


def tune(root: Path, rows: list[Record]) -> None:
    loaded = [(r, *load(root, r, "tune")) for r in rows]
    fit = fit_route(
        np.stack([d["features"] for _, d, _ in loaded]),
        np.asarray([r["condition"] != "DI" for r, _, _ in loaded], dtype=float),
    )
    eligible = [
        (r, d, b) for r, d, b in loaded if r["condition"] != "DI" and fit.applies(d["features"])
    ]
    if not eligible:
        raise ValueError("No rendered tuning item routed")
    base = np.mean([fast_score(r["reference"], b) for r, _, b in eligible], axis=0)
    # Prespecified small grid; select attack policy first, then tail/echo refinement
    # using the same tuning split. The independent validation is never loaded here.
    output = []
    for f, a, minimum, anchor in itertools.product(
        (0.30, 0.38, 0.47, 0.55), (0.45, 0.60, 0.70), (4, 7), (False, True)
    ):
        decoder = Decoder(f, a, minimum, anchor)
        scores = np.mean(
            [fast_score(r["reference"], predict(d, decoder)) for r, d, _ in eligible], axis=0
        )
        output.append({"decoder": asdict(decoder), "scores": scores.tolist()})
    onset_led = Decoder(0.38, 0.70, 4, False, onset_led=True)
    onset_scores = np.mean(
        [fast_score(r["reference"], predict(d, onset_led)) for r, d, _ in eligible], axis=0
    )
    output.append({"decoder": asdict(onset_led), "scores": onset_scores.tolist()})
    # Rank onset first, but candidate must also allow positive offset improvement
    # after bounded release tuning. Retain the six highest-onset candidates.
    top = sorted(output, key=lambda r: r["scores"][0], reverse=True)[:6]
    refined = []
    for initial in top:
        for trim, echo in itertools.product((0.0, 0.035, 0.07, 0.12, 0.18), (False, True)):
            decoder = Decoder(**dict(initial["decoder"], trim=trim, echo=echo))
            scores = np.mean(
                [fast_score(r["reference"], predict(d, decoder)) for r, d, _ in eligible], axis=0
            )
            refined.append({"decoder": asdict(decoder), "scores": scores.tolist()})
    valid = [r for r in refined if np.all(np.asarray(r["scores"]) > base)]
    write(root / "tuning-grid.json", {"initial": output, "refined": refined, "base": base.tolist()})
    if not valid:
        raise ValueError("No tuning decoder improved both metrics")
    selected = max(valid, key=lambda r: sum(np.asarray(r["scores"]) - base))
    write(
        root / "selection.json",
        {
            "route": asdict(fit),
            "decoder": selected["decoder"],
            "tune_scores": selected["scores"],
            "base_scores": base.tolist(),
            "routed": [r["id"] for r, _, _ in eligible],
        },
    )


def compare(root: Path, rows: list[Record], split: str) -> list[Record]:
    selected = read(root / "selection.json")
    route, decoder = Route(**selected["route"]), Decoder(**selected["decoder"])
    output = []
    for row in rows:
        d, old = load(root, row, split)
        routed = route.applies(d["features"])
        new = predict(d, decoder) if routed else old
        old_records, new_records = [asdict(n) for n in old], [asdict(n) for n in new]
        result = {
            "id": row["id"],
            "condition": row["condition"],
            "performance": row.get("performance", row.get("scene", row["id"])),
            "route_score": route.score(d["features"]),
            "routed": routed,
            "source_sha256": row["source_sha256"],
            "baseline": score(row["reference"], old_records),
            "candidate": score(row["reference"], new_records),
            "baseline_notes": old_records,
            "candidate_notes": new_records,
        }
        output.append(result)
    write(root / f"{split}-items.json", output)
    return output


def summary(rows: list[Record]) -> Record:
    groups: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(row)
        if row["condition"] != "DI":
            groups["all_effects"].append(row)
    result = {}
    for name, group in groups.items():
        pairs = np.asarray(
            [[[r[arm][k] for k in KEYS] for arm in ("baseline", "candidate")] for r in group]
        )
        changes = pairs[:, 1] - pairs[:, 0]
        result[name] = {
            "n": len(group),
            "routed": sum(r["routed"] for r in group),
            "baseline_mean": pairs[:, 0].mean(axis=0).tolist(),
            "candidate_mean": pairs[:, 1].mean(axis=0).tolist(),
            "baseline_sd": pairs[:, 0].std(axis=0).tolist(),
            "candidate_sd": pairs[:, 1].std(axis=0).tolist(),
            "delta": changes.mean(axis=0).tolist(),
            "wins": (changes > 0).sum(axis=0).tolist(),
            "losses": (changes < 0).sum(axis=0).tolist(),
            "paired": {
                key: paired_stats(
                    [
                        (
                            str(r["performance"]).split("-")[0]
                            if r["condition"].startswith("out3")
                            else str(r["performance"]),
                            r["baseline"][key],
                            r["candidate"][key],
                        )
                        for r in group
                    ]
                )
                for key in KEYS
            },
        }
    return result


def validate(root: Path, rows: list[Record]) -> None:
    results = compare(root, rows, "validation")
    metrics = summary(results)
    passed = all(d > 0 for d in metrics["all_effects"]["delta"]) and all(
        d >= 0 for d in metrics["DI"]["delta"]
    )
    write(
        root / "validation-summary.json",
        {"passed": passed, "metrics": metrics, "selection_sha256": digest(root / "selection.json")},
    )
    print(metrics, flush=True)


def real_test(root: Path, real: Path) -> None:
    validation = read(root / "validation-summary.json")
    if not validation["passed"]:
        raise ValueError("Do not open final data after a failed validation gate")
    if validation["selection_sha256"] != digest(root / "selection.json"):
        raise ValueError("Selection changed after validation")
    if (root / "real-items.json").exists():
        raise FileExistsError("Final data have been scored already")
    frozen = real / "di-tab-v1.json"
    if digest(frozen) != REAL_DIGEST:
        raise ValueError("Frozen real manifest changed")
    rows = [r for r in read(frozen)["items"] if r["condition"] != "mix"]
    if len(rows) != 113:
        raise ValueError("Expected 5 DI plus 108 QC captures")
    cache(root, rows, "real")
    results = compare(root, rows, "real")
    # Exact baseline replay against real-gt raw predictions, bound to source hash.
    for row, item in zip(rows, results, strict=True):
        previous = read(real / "master-runs" / row["id"] / "result.json")
        source = read(real / "master-runs" / row["id"] / "source.json")
        if (
            source["mix_sha256"] != row["source_sha256"]
            or previous["raw"] != item["baseline_notes"]
        ):
            raise ValueError(f"Baseline mismatch: {row['id']}")
    groups = {
        "balance_7B-G": [
            r
            for r in results
            if r["condition"] == "out3-balance" and not r["performance"].startswith("7A")
        ],
        "balance_high": [
            r
            for r in results
            if r["condition"] == "out3-balance"
            and r["performance"] in HIGH
            and not r["performance"].startswith("7A")
        ],
        "DI": [r for r in results if r["condition"] == "DI"],
        "all": results,
    }
    metrics = {k: summary(v) for k, v in groups.items()}
    passed = all(d > 0 for d in metrics["balance_7B-G"]["all_effects"]["delta"]) and all(
        d >= 0 for d in metrics["DI"]["DI"]["delta"]
    )
    write(
        root / "real-summary.json",
        {"passed": passed, "baseline_replay": len(rows), "metrics": metrics},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("tune", "validation", "real"))
    parser.add_argument("--real", type=Path)
    args = parser.parse_args()
    root = args.root
    if args.stage == "real":
        if args.real is None:
            parser.error("--real is required for final test")
        real_test(root, args.real)
    else:
        if args.stage == "validation" and not (root / "selection.json").is_file():
            raise ValueError("Freeze tuning selection before validation")
        rows = [r for r in read(root / "render" / "renders.json") if r["split"] == args.stage]
        if len(rows) != 36:
            raise ValueError("Expected 6 pieces and 6 conditions per split")
        cache(root, rows, args.stage)
        if args.stage == "tune":
            tune(root, rows)
            compare(root, rows, "tune")
        else:
            validate(root, rows)


if __name__ == "__main__":
    main()
