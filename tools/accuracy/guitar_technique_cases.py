"""Written TAB technique coverage on the frozen direct guitar recordings."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from .paired_cases import paired_metrics


def tab_marks(item, profile, source, kind):
    from arrangement.allocation import arrange, parts
    from arrangement.score.notation import score_xml
    from arrangement.score.tablature import tab_xml
    from research.guitar_motion_score import classify
    from research.guitar_technique_score import tab_notes

    decisions = arrange(source, profile)
    result = []
    for track in parts(source, profile, decisions):
        if track[0]["instrument"] != "guitar":
            continue
        xml = tab_xml(
            score_xml(item["id"], source["tempo"], [track], decisions, source, True),
            "guitar",
        )
        options = {} if kind == "palm_mute" else {"classify": classify}
        result.extend(n for n in tab_notes(xml, **options) if kind in n["kinds"])
    return result


def technique_source(
    item,
    frozen,
    *,
    broader=False,
    pull=False,
    dedicated=True,
    origin="user_supplied",
    inject=False,
):
    from acoustic.guitar_techniques import add_strict_palm_evidence
    from acoustic.note_model import NoteSpan
    from acoustic.source_evidence import SourceEvidence
    from acoustic.structure import rank_phrases
    from acoustic.transcription import GridTranscriber
    from acoustic.transcription_media import decode
    from research.guitar_technique_score import CachedBasicPitch, fixed_grid

    x = decode(Path(item["audio"]))
    timeline = frozen["timeline"] if frozen else fixed_grid(item["seconds"])
    notes = [NoteSpan(**n) for n in item["raw_notes"]]
    enabled_broader = broader and not inject
    enabled_pull = pull and not inject
    with patch(
        "acoustic.guitar_techniques.add_strict_palm_evidence",
        side_effect=(lambda *a, **k: None)
        if inject and not broader and not pull
        else add_strict_palm_evidence,
    ):
        result = GridTranscriber(
            CachedBasicPitch(notes),
            dedicated_guitar=dedicated,
            guitar_palm_mute=enabled_broader,
            guitar_pull_off=enabled_pull,
        ).transcribe(
            "guitar",
            origin,
            x,
            timeline,
            frozen["beats_per_bar"] if frozen else 4,
            frozen["steps_per_beat"] if frozen else 4,
        )
    evidence = SourceEvidence(x, timeline)
    evidence.add_track(result)
    phrases = evidence.phrases
    rank_phrases(phrases, timeline)
    if frozen:
        source = deepcopy(frozen)
        actual = {(p["instrument"], p["bar"]): p for p in phrases}
        # Keep exactly the frozen grid and string evidence; recompute the technique
        # through the actual production route, never copy prior technique marks.
        for phrase in source["phrases"]:
            phrase.pop("guitar_technique_evidence", None)
            candidate = actual.get((phrase["instrument"], phrase["bar"]))
            if candidate and candidate.get("guitar_technique_evidence"):
                if (
                    candidate["cells"] != phrase["cells"]
                    or candidate["continuations"] != phrase["continuations"]
                ):
                    raise ValueError("Technique grid differs from frozen score")
                phrase["guitar_technique_evidence"] = candidate[
                    "guitar_technique_evidence"
                ]
    else:
        source = {
            "title": item["id"],
            "tempo": 120,
            "beats_per_bar": 4,
            "steps_per_beat": 4,
            "timeline": timeline,
            "phrases": phrases,
        }
        if any(p.get("guitar_technique_evidence") for p in phrases):
            # Original evaluation applied TabCNN to marked clips. Only run that
            # small ONNX model if the detector proposes a mark.
            from acoustic.guitar_string_evidence import add_string_evidence

            add_string_evidence(Path(item["audio"]), source["phrases"], timeline)
    source.pop("guitar_palm_mute", None)
    source.pop("guitar_pull_off", None)
    if enabled_broader:
        source["guitar_palm_mute"] = True
    if enabled_pull:
        source["guitar_pull_off"] = True
    return source


def counts_metrics(score):
    return {"tp": score["tp"], "negative_fp": -score["fp"], "negative_fn": -score["fn"]}


def pm_metrics(item, written, old_marks, broader, route):
    from research.guitar_technique import count

    score = count(item, written, "palm_mute", 0.05)
    result = {f"on/{k}": v for k, v in counts_metrics(score).items()}
    result["written_marks_equal"] = float(written == old_marks)
    if broader:
        result["route_equal"] = float(route)
    return result


def guitar_technique(ctx):
    from research.guitar_technique import count

    root = ctx.root / "guitar-technique-2"
    pm = root / "pm"
    ctx.file(root / "PM-SPLIT.md")
    ctx.file(root / "SPLIT.md")
    ctx.file(pm / "frozen-code.txt")
    ctx.file(pm / "tuning-strict.json")
    ctx.file(pm / "tuning.json")
    ctx.file(
        root / "data/agpt-selection.json",
        "329e2576b02772e77bacb15381914459c9f5def89f37fd0157c8d00bde7a1dce",
    )
    profile = json.loads(Path("profiles/band-live.json").read_text())
    for broader in (False, True):
        prefix = "broader" if broader else "strict"
        cohorts = [
            "agpt" if broader else "agpt-confirm",
            "p2-di",
            "p2-amp",
            "idmt-fs",
            "idmt-lp",
            "idmt-negative",
        ]
        for cohort in cohorts:
            source_dir = pm / f"test-{cohort}"
            label = (
                "eval-test-" + cohort
                if broader
                else "eval-strict-agpt-confirm"
                if cohort == "agpt-confirm"
                else "eval-strict-test-" + cohort
            )
            folder = pm / label
            verify = (
                "verified-"
                + ("" if broader else "strict-")
                + "test-"
                + cohort
                + ".json"
            )
            prior = {r["id"]: r for r in ctx.read(folder / "per-item.json")}
            written = {r["id"]: r for r in ctx.read(pm / verify)}
            if prior.keys() != written.keys():
                raise ValueError("Technique receipt identities differ")
            ctx.fast_limits[prefix + "/" + cohort] = (
                0 if cohort.startswith("p2-") else 2 if cohort == "idmt-negative" else 1
            )
            selected = sorted(
                prior, key=lambda ident: sha256(ident.encode()).hexdigest()
            )
            if cohort == "idmt-negative":
                selected = selected[:120]
            strict_rows = (
                {
                    r["id"]: r
                    for r in ctx.read(
                        pm / ("eval-strict-test-" + cohort) / "per-item.json"
                    )
                }
                if broader and cohort != "agpt"
                else {}
            )
            for ident in selected:
                old = prior[ident]
                path = source_dir / (ident + ".json")
                item = ctx.read(path)
                old_marks = old["endpoints"]["tab"]["marks"]["candidate"]
                if len(old_marks) != written[ident]["written_marks"]:
                    raise ValueError("Technique receipt mark count differs")
                saved = folder / "scores" / ident / "candidate.source.json"
                frozen = ctx.read(saved) if saved.is_file() else None
                if frozen is None and old_marks:
                    raise ValueError("Missing frozen written score evidence")
                expected = pm_metrics(item, old_marks, old_marks, broader, True)
                if counts_metrics(old["endpoints"]["tab"]["candidate"]) != {
                    k.removeprefix("on/"): v
                    for k, v in expected.items()
                    if k.startswith("on/")
                }:
                    raise ValueError("Technique reference count changed")
                if not broader:
                    off_score = count(item, [], "palm_mute", 0.05)
                elif cohort != "agpt":
                    off_score = strict_rows[ident]["endpoints"]["tab"]["candidate"]
                else:
                    # This earlier AG-PT split has no strict-default receipt;
                    # its broader marks remain pinned without inventing a gain.
                    off_score = None
                if off_score is not None:
                    expected.update(
                        {
                            k: v
                            for k, v in paired_metrics(
                                counts_metrics(off_score),
                                counts_metrics(old["endpoints"]["tab"]["candidate"]),
                            ).items()
                            if k.startswith("gain/")
                        }
                    )

                def evaluate(
                    r=item, f=frozen, marks=old_marks, b=broader, pinned_off=off_score
                ):
                    source = technique_source(r, f, broader=b, inject=ctx.inject)
                    actual = tab_marks(r, profile, source, "palm_mute")
                    result = pm_metrics(
                        r, actual, marks, b, source.get("guitar_palm_mute") is True
                    )
                    off_doc = technique_source(r, f, broader=b, inject=True)
                    off = tab_marks(r, profile, off_doc, "palm_mute")
                    if pinned_off is not None:
                        paired = paired_metrics(
                            counts_metrics(count(r, off, "palm_mute", 0.05)),
                            counts_metrics(count(r, actual, "palm_mute", 0.05)),
                        )
                        result.update(
                            {k: v for k, v in paired.items() if k.startswith("gain/")}
                        )
                    return result

                inputs = [(item["audio"], item["audio_sha256"])]
                if "label" in item:
                    inputs.append((item["label"], item["label_sha256"]))
                ctx.add(prefix + "/" + cohort, ident, expected, evaluate, inputs)
    pull_off(ctx, root, profile)
    scope_and_controls(ctx, root, profile)


def pull_count(item, written):
    from research.guitar_legato_eval import window_count
    from research.guitar_technique import count

    if "beats" in item:
        return window_count(
            item, [{**r, "kind": "pull_off"} for r in written], "pull_off"
        )
    if "category" in item:
        positive = item["category"] == "pull_off"
        present = bool(written)
        return {
            "tp": int(positive and present),
            "fp": int(not positive and present),
            "fn": int(positive and not present),
        }
    return count(item, written, "pull_off", 0.05)


def pull_metrics(item, written, prior, route):
    # Prior receipts also contain motion kinds not accepted in the product.
    def compact(rows):
        return [{**r, "kinds": ["pull_off"]} for r in rows]

    return {
        **{f"on/{k}": v for k, v in counts_metrics(pull_count(item, written)).items()},
        "written_marks_equal": float(compact(written) == compact(prior)),
        "route_equal": float(route),
    }


def pull_off(ctx, root, profile):
    selection = ctx.read(root / "review-fix-metrics/selection.json")
    included = {r["id"] for r in selection["included"]}
    for cohort in (
        "oslo",
        "egipt-fresh",
        "egipt-dyn",
        "synthetic",
        "idmt-lp",
        "idmt-negative",
    ):
        folder = (
            root / "review-fix-metrics/eval-test-egipt-fresh"
            if cohort == "egipt-fresh"
            else root / "eval-test-idmt-negative-tab"
            if cohort == "idmt-negative"
            else root / f"eval-test-{cohort}"
        )
        old_rows = ctx.read(folder / "per-item.json")
        if cohort == "egipt-fresh" and {r["id"] for r in old_rows} != included:
            raise ValueError("Independent EG-IPT holdout differs")
        ctx.fast_limits["pull-off/" + cohort] = 1 if cohort != "idmt-negative" else 2
        if cohort == "idmt-negative":
            old_rows = sorted(
                old_rows, key=lambda row: sha256(row["id"].encode()).hexdigest()
            )[:120]
        for old in old_rows:
            ident = old["id"]
            item = ctx.read(root / f"test-{cohort}" / (ident + ".json"))
            marks = [r for r in old["predictions"]["tab"] if "pull_off" in r["kinds"]]
            saved = root / "pull-opt-in-frozen-replay" / cohort / ident / "source.json"
            source = ctx.read(saved) if saved.is_file() else None
            if source is None and marks:
                raise ValueError("Missing frozen pull-off source")
            expected = pull_metrics(item, marks, marks, True)
            expected.update(
                {
                    k: v
                    for k, v in paired_metrics(
                        counts_metrics(pull_count(item, [])),
                        counts_metrics(pull_count(item, marks)),
                    ).items()
                    if k.startswith("gain/")
                }
            )
            old_score = old["results"]["tab"]["pull_off"]
            old_score = old_score.get(
                "window", old_score.get("clip", old_score.get("onset50"))
            )
            if counts_metrics(old_score) != {
                k.removeprefix("on/"): v
                for k, v in expected.items()
                if k.startswith("on/")
            }:
                raise ValueError("Pull-off reference count differs")

            def evaluate(r=item, f=source, m=marks):
                doc = technique_source(r, f, pull=True, inject=ctx.inject)
                actual = tab_marks(r, profile, doc, "pull_off")
                off_doc = technique_source(r, f, pull=True, inject=True)
                off = tab_marks(r, profile, off_doc, "pull_off")
                return {
                    **pull_metrics(r, actual, m, doc.get("guitar_pull_off") is True),
                    **{
                        k: v
                        for k, v in paired_metrics(
                            counts_metrics(pull_count(r, off)),
                            counts_metrics(pull_count(r, actual)),
                        ).items()
                        if k.startswith("gain/")
                    },
                }

            inputs = [(item["audio"], item["audio_sha256"])]
            if "label" in item:
                inputs.append((item["label"], item["label_sha256"]))
            ctx.add("pull-off/" + cohort, ident, expected, evaluate, inputs)


def scope_and_controls(ctx, root, profile):
    pm = root / "pm"
    # The exact smallest positive P2 recording is fixed by the published class,
    # not by the current prediction. Both scope controls must emit no written cue.
    positives = [
        ctx.read(p)
        for p in sorted((pm / "test-agpt-confirm").glob("*_palmmute_*.json"))
    ]
    item = min(positives, key=lambda r: (r["seconds"], r["id"]))
    for name in ("separated", "non-dedicated-alias"):

        def replay(n=name, r=item):
            import shutil

            from acoustic.analyzer import AudioAnalyzer
            from stem_separation.demucs import EvidenceTrack

            audio = Path(r["audio"])
            if n == "separated":

                class SavedEstimate:
                    def extract(self, mix, folder):
                        target = folder / "guitar.wav"
                        shutil.copyfile(audio, target)
                        return [EvidenceTrack("guitar", target, "guitar_estimate")]

                analyzer = AudioAnalyzer(separator=SavedEstimate())
                options = {}
            else:
                analyzer = AudioAnalyzer()
                # A direct guitar alias is intentionally equivalent to guitar.
                # This alias is imported through the non-dedicated prepared route.
                options = {"stems": {"lead-guitar": audio}, "prepared_input": True}
            doc = analyzer.analyze(
                audio,
                ctx.output / "scope" / n,
                bpm=120,
                first_downbeat=0,
                steps_per_beat=4,
                **options,
            )
            return {
                "negative_written_marks": -len(tab_marks(r, profile, doc, "palm_mute"))
            }

        ctx.add(
            "scope",
            name,
            {"negative_written_marks": 0},
            replay,
            [(item["audio"], item["audio_sha256"])],
        )

    # Test real analyzer flags on one frozen positive recording. This is the
    # route contract in addition to the controlled frozen-note scoring path.
    for flag in ("guitar_palm_mute", "guitar_pull_off"):

        def route(f=flag, r=item):
            from acoustic.analyzer import AudioAnalyzer

            audio = Path(r["audio"])
            result = AudioAnalyzer().analyze(
                audio,
                ctx.output / "route" / f,
                stems={"guitar": audio},
                bpm=120,
                first_downbeat=0,
                steps_per_beat=4,
                **({} if ctx.inject else {f: True}),
            )
            return {"route_equal": float(result.get(f) is True)}

        ctx.add(
            "actual-route",
            flag,
            {"route_equal": 1.0},
            route,
            [(item["audio"], item["audio_sha256"])],
            quick=False,
        )

    controls = ctx.read(root / "review/round2/exercise.json")
    base = ctx.root / "tab-strings/independent"
    for row in controls:
        ident = row["id"]
        folder = base / "grid4/sources" / ident
        doc = ctx.read(folder / "source.json")
        track = doc["tracks"][0]
        item = {
            "id": ident,
            "audio": str(folder / track["path"]),
            "seconds": doc["duration_seconds"],
            "raw_notes": track["model_notes"],
        }
        for kind in ("palm_mute", "pull_off"):
            prior = (
                sum(m.startswith("P from fret") for m in row["written"])
                if kind == "pull_off"
                else 0
            )

            def evaluate(r=item, f=doc, k=kind):
                result = technique_source(r, f, pull=k == "pull_off", inject=ctx.inject)
                marks = tab_marks(r, profile, result, k)
                return {"negative_written_marks": -len(marks)}

            # Fixed full-only ordinary exercise recordings; the measured 33
            # opt-in pull-off false positives are a cost, not a tuned threshold.
            expected = {"negative_written_marks": -prior}
            ctx.add(
                "ordinary/" + kind,
                ident,
                expected,
                evaluate,
                [(item["audio"], track["sha256"])],
                quick=False,
            )
