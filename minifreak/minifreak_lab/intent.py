"""Parse an explicitly limited Korean/English vocabulary with source offsets."""

import json
import re
from pathlib import Path
from typing import Any

VOCABULARY = Path(__file__).with_name("data") / "tone-vocabulary.json"


def parse(prompt: str, vocabulary_path: Path = VOCABULARY) -> dict[str, Any]:
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    terms: dict[str, tuple[str, str]] = {}
    for family, aliases in vocabulary["families"].items():
        terms.update({alias: ("family", family) for alias in aliases})
    for axis, levels in vocabulary["axes"].items():
        for direction, aliases in levels.items():
            terms.update({alias: (axis, direction) for alias in aliases})
    for kind in ("prefix_negations", "suffix_negations", "connectors"):
        for word in vocabulary[kind]:
            terms.setdefault(word, (kind, word))
    pattern = "|".join(
        r"\s+".join(re.escape(word) for word in alias.split())
        for alias in sorted(terms, key=lambda term: (-len(term), term))
    )
    tokens = re.compile(rf"(?<!\w)(?:{pattern})(?!\w)|\w+", re.IGNORECASE)
    hits: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    lexical = list(tokens.finditer(prompt))
    cursor = 0
    while cursor < len(lexical):
        match = lexical[cursor]
        key = " ".join(match[0].lower().split())
        kind, value = terms.get(key, ("unsupported", key))
        start, end = match.span()
        negated = False
        offset = cursor
        if kind == "prefix_negations" and cursor + 1 < len(lexical):
            following = lexical[cursor + 1]
            following_key = " ".join(following[0].lower().split())
            next_kind, next_value = terms.get(following_key, ("unsupported", following_key))
            if (
                next_kind in {"family", *vocabulary["axes"]}
                and prompt[end : following.start()].isspace()
            ):
                kind, value, key = next_kind, next_value, following_key
                end, negated, offset = following.end(), True, cursor + 1
        if kind in {"family", *vocabulary["axes"]} and offset + 1 < len(lexical):
            following = lexical[offset + 1]
            if (
                following[0] in vocabulary["suffix_negations"]
                and prompt[end : following.start()].isspace()
            ):
                end, negated, offset = following.end(), True, offset + 1
        span = {"text": prompt[start:end], "start": start, "end": end}
        if kind in {"family", *vocabulary["axes"]}:
            if key in vocabulary["negation_stems"] and not negated:
                unsupported.append(span)
            else:
                hits.append({**span, "kind": kind, "value": value, "negated": negated})
        elif kind != "connectors":
            unsupported.append(span)
        cursor = offset + 1

    covered: set[int] = set()
    for match in lexical:
        covered.update(range(*match.span()))
    for offset, char in enumerate(prompt):
        if offset not in covered and not char.isspace() and char not in ".,!?;:-":
            unsupported.append({"text": char, "start": offset, "end": offset + 1})
    unsupported.sort(key=lambda span: span["start"])
    axes: dict[str, str] = {}
    conflicts = []
    exclusions = []
    family = None
    for kind in ("family", *vocabulary["axes"]):
        positive = {hit["value"] for hit in hits if hit["kind"] == kind and not hit["negated"]}
        negative = {hit["value"] for hit in hits if hit["kind"] == kind and hit["negated"]}
        if len(positive) > 1 or positive & negative:
            conflicts.append(kind)
        elif negative and not positive:
            exclusions.append(kind)
        elif positive:
            selected = next(iter(positive))
            if kind == "family":
                family = selected
            else:
                axes[kind] = selected

    status = "parsed"
    if conflicts or exclusions or family is None:
        status = "needs_clarification"
    elif unsupported or not axes:
        status = "unsupported_measurement"
    return {
        "format": "minifreak-lab.tone-intent.v1",
        "prompt": prompt,
        "status": status,
        "family": family,
        "axes": axes,
        "spans": hits,
        "unsupported_spans": unsupported,
        "conflicts": conflicts,
        "unresolved_negations": exclusions,
        "unspecified_axes": [
            axis for axis in vocabulary["axes"] if not any(hit["kind"] == axis for hit in hits)
        ],
    }
