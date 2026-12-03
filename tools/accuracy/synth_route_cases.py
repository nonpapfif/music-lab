"""Exercise the production separated ranker route with a frozen query matrix.

No renderer is opened. The candidate feature seam is supplied with the saved
held-out pair vectors and the call stops after the real ranking/selection stage.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .core import load


def matcher_ranking(output, pair, inject):
    import numpy as np
    from minifreak_lab import matcher
    from minifreak_lab.match_midi import MidiPhrase
    from minifreak_lab.match_render import PatchInspection, write_raw_wav
    from minifreak_lab.match_stem_features import PAIR_COLUMNS
    from minifreak_lab.match_stem_ranker import CONFIG_SHA, STEM_NAMES, rank_scores

    class Ranked(Exception):
        pass

    output.mkdir(parents=True)
    target = output / "synth.wav"
    midi = output / "phrase.mid"
    midi.write_bytes(b"ranking-only-fixture")
    rate = 48000
    t = np.arange(rate) / rate
    spans = ((0.05, 0.35), (0.45, 0.75))
    gate = ((t >= 0.05) & (t < 0.35)) | ((t >= 0.45) & (t < 0.75))
    audio = np.stack([0.2 * gate * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
    write_raw_wav(target, audio, rate)
    names = sorted(STEM_NAMES - {"synth"})
    for name in names:
        write_raw_wav(output / (name + ".wav"), audio * 0.1, rate)
    stem_map = output / "stem-map.json"
    stem_map.write_text(json.dumps({n: n + ".wav" for n in names}))
    presets = [output / f"{i:03}.native" for i in range(len(pair))]
    for preset in presets:
        preset.write_text(preset.stem)
    candidate_index = {p: i for i, p in enumerate(presets)}

    def evaluate(_cache, source, _edits, _reference):
        i = candidate_index[source]
        score = float(pair[i, PAIR_COLUMNS.index("synth")])
        return SimpleNamespace(
            score={"score": score},
            features=SimpleNamespace(peak=0.2),
            artifacts=SimpleNamespace(wav=target, preset=source),
            record=lambda: {"status": "ranked"},
        )

    with (
        patch.object(matcher, "_factory_candidates", return_value=presets),
        patch.object(matcher, "MiniFreakRenderer") as renderer_type,
        patch.object(matcher, "catalog", return_value=[]),
        patch.object(matcher, "measure_references", return_value={}),
        patch.object(matcher, "measure_stem", return_value={}),
        patch.object(matcher, "paired_components", side_effect=list(pair)),
        patch.object(matcher, "RenderCache") as cache_type,
        patch.object(matcher, "_evaluate", side_effect=evaluate),
        patch.object(matcher, "_search", side_effect=Ranked),
    ):
        renderer = renderer_type.return_value.__enter__.return_value
        renderer.plugin_identity = "saved-feature-route-fixture"
        renderer.plugin_version = "none"
        renderer.midi_info = MidiPhrase((), spans, 0.8)
        renderer.inspect.return_value = PatchInspection("Frozen", {}, {}, (), ())
        cache = cache_type.return_value
        cache.hits = 0
        cache.render_count = 0
        cache.render_seconds = 0
        cache.root = output / "cache"
        try:
            matcher.match(
                target,
                midi,
                output / "match",
                cache.root,
                presets=[str(p) for p in presets],
                tail_seconds=0.2,
                max_trials=0,
                factory_ranking="baseline" if inject else "separated",
                stem_map=None if inject else stem_map,
            )
        except Ranked:
            pass
        else:
            raise ValueError("Matcher did not reach the post-ranking boundary")
    report = load(output / "match/manifest.json")
    return ranker_route_metrics(report, presets, rank_scores(pair), CONFIG_SHA)


def ranker_route_metrics(report, presets, expected, config_sha):
    expected = list(expected)
    route = report["factory_ranking"]
    actual = [r["ranking_score"] for r in report["factory_candidates"]]
    winner = min(range(len(expected)), key=expected.__getitem__)
    return {
        "route_method_equal": float(route.get("method") == "separated_ranker_v1"),
        "config_sha256_equal": float(route.get("config_sha256") == config_sha),
        "scores_equal": float(actual == expected),
        "winner_equal": float(
            Path(report["selected_source"]["source"]) == presets[winner]
        ),
    }


def synth_route(ctx):
    from hashlib import sha256

    from research.synth_stem_rank import load_matrix

    folder = ctx.root / "synth-tone/round3/test"
    receipt = ctx.read(folder / "feature-receipt.json")
    ctx.file(folder / "manifest.json", receipt["manifest_sha256"])
    ctx.file(folder / "features.npz", receipt["features_sha256"])
    details, matrix = load_matrix(folder)
    index = min(
        range(len(details["query_rows"])),
        key=lambda i: sha256(str(details["query_rows"][i]["id"]).encode()).hexdigest(),
    )
    pair = matrix["pair"][index]

    def both_arms():
        off = matcher_ranking(ctx.output / "ranking-route-off", pair, True)
        on = matcher_ranking(ctx.output / "ranking-route-on", pair, ctx.inject)
        return {
            **on,
            "gain/route_method_equal": on["route_method_equal"]
            - off["route_method_equal"],
        }

    ctx.add(
        "round3-route",
        "frozen-query",
        {
            "route_method_equal": 1.0,
            "config_sha256_equal": 1.0,
            "scores_equal": 1.0,
            "winner_equal": 1.0,
            "gain/route_method_equal": 1.0,
        },
        both_arms,
    )
