"""Beat-synchronous spectral evidence for recording structure."""

from collections import Counter
from itertools import pairwise
from typing import Any

import numpy as np
from scipy import fft, ndimage, signal
from scipy.cluster import hierarchy
from scipy.spatial.distance import cdist, squareform

from .clock_features import RATE, Audio
from .section_role_model import CLASSES, COEFFICIENTS, INTERCEPT, MODEL_SHA256, THRESHOLD


def spectral_frames(audio: Audio) -> tuple[Audio, Audio]:
    """Return frame centers and chroma, MFCC and band-activity descriptors."""
    size, hop = 4096, 1024
    frequencies = np.fft.rfftfreq(size, 1 / RATE)
    mel_frequencies = 700 * np.expm1(np.linspace(np.log1p(55 / 700), np.log1p(10000 / 700), 42))
    lower, center, upper = mel_frequencies[:-2], mel_frequencies[1:-1], mel_frequencies[2:]
    mel = np.maximum(
        0,
        np.minimum(
            (frequencies[:, None] - lower) / (center - lower),
            (upper - frequencies[:, None]) / (upper - center),
        ),
    )
    pitched = (frequencies >= 65) & (frequencies <= 4000)
    cents = 69 + 12 * np.log2(frequencies[pitched] / 440)
    # Pitch-class interpolation reduces bin quantization and small tuning errors.
    chroma_weights = np.maximum(0, 1 - abs((cents[:, None] - np.arange(12) + 6) % 12 - 6))
    bands = np.array([35, 120, 300, 650, 1400, 3000, 7000, 11025])
    band_weights = (frequencies[:, None] >= bands[:-1]) & (frequencies[:, None] < bands[1:])
    padded = np.pad(audio, (size // 2, size // 2))
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    window = np.hanning(size)
    result = []
    previous = np.zeros(size // 2 + 1)
    for start in range(0, len(windows), 256):
        power = abs(fft.rfft(windows[start : start + 256] * window)) ** 2
        log_mel = np.log1p(power @ mel)
        mfcc = fft.dct(log_mel, type=2, axis=1, norm="ortho")[:, 1:14]
        peaks = power[:, pitched]
        peak_mask = (peaks >= np.roll(peaks, 1, axis=1)) & (peaks >= np.roll(peaks, -1, axis=1))
        chroma = (np.sqrt(peaks) * peak_mask) @ chroma_weights
        chroma /= np.maximum(chroma.sum(axis=1, keepdims=True), 1e-6)
        levels = np.log1p(power @ band_weights.astype(float))
        amplitudes = np.log1p(np.sqrt(power))
        flux = np.maximum(0, np.diff(amplitudes, axis=0, prepend=previous[None, :])).mean(
            axis=1, keepdims=True
        )
        previous = amplitudes[-1]
        result.append(np.column_stack((chroma, mfcc, levels, flux)))
    return np.arange(len(windows)) * hop / RATE, np.concatenate(result)


def bar_descriptors(audio: Audio, timeline: list[dict[str, Any]]) -> Audio:
    times, frames = spectral_frames(audio)
    bars = []
    for bar in timeline:
        beats = [*bar["beats"], bar["end"]]
        samples = []
        for start, end in pairwise(beats):
            first, last = np.searchsorted(times, [start, end])
            first = min(first, len(times) - 1)
            interval = frames[first : max(first + 1, last)]
            samples.append(interval.mean(axis=0))
        bars.append(np.mean(samples, axis=0))
    return np.asarray(bars)


def standardized(features: Audio) -> Audio:
    scale = np.maximum(np.std(features, axis=0), 1e-4)
    return np.clip((features - np.median(features, axis=0)) / scale, -3, 3)


def spectral_distances(bars: Audio) -> tuple[Audio, Audio, Audio]:
    """Separate tonality, timbral shape and band-level activity."""

    def distance(view: Audio) -> Audio:
        normalized = standardized(view)
        return cdist(normalized, normalized) / np.sqrt(view.shape[1])

    return distance(bars[:, :12]), distance(bars[:, 12:25]), distance(bars[:, 25:])


def checkerboard(distance: Audio, span: int) -> Audio:
    """Cross-region dissimilarity after removing within-region variation."""
    count = len(distance)
    novelty = np.zeros(count)
    for k in range(1, count):
        width = min(span, k, count - k)
        if width < max(1, span // 2):
            continue
        left, right = slice(k - width, k), slice(k, k + width)
        novelty[k] = max(
            0.0,
            distance[left, right].mean()
            - 0.5 * (distance[left, left].mean() + distance[right, right].mean()),
        )
    return novelty


def normalized_novelty(distance: Audio, bar_seconds: float, seconds: float) -> Audio:
    values = checkerboard(distance, max(1, round(seconds / bar_seconds)))
    return values / max(float(np.quantile(values, 0.92)), 1e-6)


def duration_boundaries(
    timeline: list[dict[str, Any]], novelty: Audio, threshold: float, minimum: float
) -> list[int]:
    """Select bar-aligned novelty peaks with a soft section-duration prior."""
    count = len(timeline)
    times = np.asarray([bar["start"] for bar in timeline] + [timeline[-1]["end"]])
    forced = [i for i in range(1, count) if timeline[i]["kind"] != timeline[i - 1]["kind"]]
    peaks = signal.find_peaks(novelty, prominence=0.03)[0]
    options = sorted({0, *forced, *map(int, peaks), count})
    scores = np.full(len(options), -np.inf)
    previous = np.zeros(len(options), dtype=int)
    scores[0] = 0
    for i, end in enumerate(options[1:], 1):
        for j, start in enumerate(options[:i]):
            duration = times[end] - times[start]
            if duration < minimum and start != 0 and end != count and end not in forced:
                continue
            if any(start < edge < end for edge in forced):
                continue
            # Time-based prior tolerates half/double-tempo and imperfect bar grids.
            prior = -0.24 * np.log(max(duration, 1) / 18) ** 2
            reward = novelty[end] - threshold if end < count and end not in forced else 0
            value = scores[j] + prior + reward
            if value >= scores[i]:
                scores[i] = value
                previous[i] = j
    boundaries = [count]
    index = len(options) - 1
    while index > 0:
        index = int(previous[index])
        boundaries.append(options[index])
    return boundaries[::-1]


def recurrence_embedding(distance: Audio) -> Audio:
    """A normalized graph emphasizes long-range repeated sequences."""
    count = len(distance)
    diagonal = np.arange(count)
    scale = max(float(np.median(distance)), 1e-6)
    affinity = np.exp(-2 * distance / scale)
    # Median filtering along diagonals retains multi-bar repeated material.
    path = ndimage.median_filter(affinity, footprint=np.eye(5, dtype=bool), mode="nearest")
    path[abs(diagonal[:, None] - diagonal) < 3] = 0
    threshold = np.quantile(path, 0.85, axis=1)
    path *= (path >= threshold[:, None]) & (path >= threshold[None, :])
    adjacent = np.diag(affinity.diagonal(1), 1)
    path += adjacent + adjacent.T
    norm = 1 / np.sqrt(np.maximum(path.sum(axis=1), 1e-8))
    normalized = path * norm[:, None] * norm[None, :]
    _, vectors = np.linalg.eigh(normalized)
    vectors = vectors[:, -min(7, count - 1) : -1]
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)


def segment_distances(distance: Audio, boundaries: list[int]) -> Audio:
    """Compare repeated passages with a small timing/phase tolerance."""
    count = len(boundaries) - 1
    distances = np.zeros((count, count))
    for i in range(count):
        a, b = boundaries[i : i + 2]
        left = np.linspace(a, b - 1, 12).round().astype(int)
        for j in range(i):
            c, d = boundaries[j : j + 2]
            right = np.linspace(c, d - 1, 12).round().astype(int)
            aligned = distance[left, right].mean()
            forward = distance[left[1:], right[:-1]].mean()
            backward = distance[left[:-1], right[1:]].mean()
            # The mean cross-region distance captures texture; the aligned
            # term distinguishes recurring harmony from unstructured similarity.
            block = distance[a:b, c:d]
            between = block.mean()
            within = 0.5 * (distance[a:b, a:b].mean() + distance[c:d, c:d].mean())
            distances[i, j] = distances[j, i] = 0.6 * min(aligned, forward, backward) + 0.4 * max(
                0, between - within
            )
    return distances


def repeat_groups(distances: Audio, threshold: float) -> np.ndarray:
    if len(distances) == 1:
        return np.ones(1, dtype=int)
    tree = hierarchy.linkage(squareform(distances, checks=False), method="average")
    return hierarchy.fcluster(tree, t=threshold, criterion="distance")


def functional_candidates(
    timeline: list[dict[str, Any]],
    bounds: list[int],
    groups: np.ndarray,
    descriptors: Audio,
    *,
    energy_weight: float = 0.5,
    edge_fraction: float = 0.18,
) -> list[str | None]:
    """Hypothesize section roles from repetition, activity and song position."""
    sections = list(pairwise(bounds))
    labels: list[str | None] = [None] * len(sections)
    eligible = [i for i, (a, _) in enumerate(sections) if timeline[a]["kind"] == "measure"]
    if len(eligible) < 3:
        return labels
    occurrences = {
        int(g): [i for i in eligible if groups[i] == g] for g in np.unique(groups[eligible])
    }
    lengths = np.array([timeline[b - 1]["end"] - timeline[a]["start"] for a, b in sections])
    song_length = float(sum(lengths))
    band_activity = standardized(descriptors[:, 25:32]).mean(axis=1)
    levels = np.array([np.median(band_activity[a:b]) for a, b in sections])
    recurring = {
        g: items
        for g, items in occurrences.items()
        if 2 <= len(items) < len(eligible) and np.median(lengths[items]) >= 4
    }
    if recurring:
        chorus = max(
            recurring,
            key=lambda g: (
                np.log(len(recurring[g]))
                + energy_weight * np.median(levels[recurring[g]])
                + 0.25 * np.log1p(8 * sum(lengths[recurring[g]]) / song_length)
            ),
        )
        chorus_items = recurring[chorus]
        for i in chorus_items:
            labels[i] = "chorus"
        for group, items in recurring.items():
            if group == chorus:
                continue
            before_chorus = sum(i + 1 in chorus_items for i in items) / len(items)
            name = (
                "prechorus"
                if before_chorus >= 0.6
                and np.median(lengths[items]) <= 0.7 * np.median(lengths[chorus_items])
                else "verse"
            )
            for i in items:
                labels[i] = name
        for i in eligible[1:-1]:
            if (
                labels[i] is None
                and len(occurrences[int(groups[i])]) == 1
                and chorus_items[0] < i < chorus_items[-1]
                and 5 <= lengths[i] <= 0.25 * song_length
            ):
                labels[i] = "bridge"
    for i, role in ((eligible[0], "intro"), (eligible[-1], "outro")):
        if (
            labels[i] is None
            and len(occurrences[int(groups[i])]) == 1
            and lengths[i] <= edge_fraction * song_length
        ):
            labels[i] = role
    return labels


FUNCTION_NAMES = ("intro", "verse", "prechorus", "chorus", "bridge", "solo", "outro", "unknown")


def role_model_features(
    timeline: list[dict[str, Any]],
    bounds: list[int],
    groups: np.ndarray,
    descriptors: Audio,
    labels: list[str | None],
) -> Audio:
    """Within-song section position, recurrence, energy and timbral statistics."""
    values = standardized(descriptors[:, 12:])
    energy = values[:, 13:20].mean(axis=1)
    times = np.asarray([bar["start"] for bar in timeline] + [timeline[-1]["end"]])
    durations = np.diff(times[bounds])
    total = times[-1]
    n = len(groups)
    rows = []
    for i, (start, end) in enumerate(pairwise(bounds)):
        same = [int(j) for j in np.flatnonzero(groups == groups[i])]
        role = labels[i] or "unknown"
        structure = [
            times[start] / total,
            times[end] / total,
            durations[i] / total,
            np.log1p(durations[i]),
            len(same),
            sum(durations[same]) / total,
            np.median(energy[start:end]),
            np.mean([np.mean(energy[bounds[j] : bounds[j + 1]]) for j in same]),
            same[0] / max(1, n - 1),
            same[-1] / max(1, n - 1),
            float(i > 0 and labels[i - 1] == "chorus"),
            float(i + 1 < n and labels[i + 1] == "chorus"),
        ]
        rows.append(
            [
                *structure,
                *(float(role == name) for name in FUNCTION_NAMES),
                *values[start:end].mean(axis=0),
                *values[start:end].std(axis=0),
            ]
        )
    return np.asarray(rows)


def estimated_roles(
    timeline: list[dict[str, Any]],
    bounds: list[int],
    groups: np.ndarray,
    descriptors: Audio,
) -> list[str | None]:
    labels = functional_candidates(timeline, bounds, groups, descriptors, energy_weight=1.5)
    if len(labels) < 3:
        return labels
    features = role_model_features(timeline, bounds, groups, descriptors, labels)
    scores = features @ np.asarray(COEFFICIENTS).T + np.asarray(INTERCEPT)
    probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    for i, probabilities_at in enumerate(probabilities):
        best = int(np.argmax(probabilities_at))
        name = CLASSES[best]
        # The structural chorus rule defines one repeated, prominent group.
        if labels[i] == "chorus" or name == "chorus" or probabilities_at[best] < THRESHOLD:
            continue
        labels[i] = None if name == "unknown" else name
    return labels


def audio_similarity(descriptors: Audio, bar_seconds: float) -> tuple[Audio, Audio]:
    """Multi-scale novelty and a combined distance for repeat discovery."""
    chroma, timbre, activity = spectral_distances(descriptors)
    novelty = np.mean(
        [
            0.25 * normalized_novelty(chroma, bar_seconds, duration)
            + 0.45 * normalized_novelty(timbre, bar_seconds, duration)
            + 0.30 * normalized_novelty(activity, bar_seconds, duration)
            for duration in (4, 8, 16)
        ],
        axis=0,
    )
    return novelty, 0.35 * chroma + 0.40 * timbre + 0.25 * activity


def recurring_excerpt(distance: Audio, start: int, end: int) -> dict[str, Any] | None:
    width = min(4, end - start)
    if width < 3:
        return None
    errors = [
        (float(np.mean(np.diagonal(distance[start : start + width, k : k + width]))), k)
        for k in range(len(distance) - width + 1)
        if k + width <= start or k >= end
    ]
    if not errors:
        return None
    error, match = min(errors)
    scale = float(np.median(distance))
    if scale <= 1e-6 or error >= 0.65 * scale:
        return None
    return {
        "source_start_bar": start + 1,
        "matching_start_bar": match + 1,
        "bars": width,
        "distance": round(error / scale, 4),
    }


def sections_from_descriptors(
    timeline: list[dict[str, Any]],
    energies: list[float],
    phrases: list[dict[str, Any]],
    descriptors: Audio,
    phrase_distance: Audio | None = None,
) -> list[dict[str, Any]]:
    """Estimate section edges, recurrence groups, and review-pending role candidates."""
    times = np.asarray([bar["start"] for bar in timeline] + [timeline[-1]["end"]])
    spacing = float(np.median(np.diff(times)))
    novelty, distance = audio_similarity(descriptors, spacing)
    boundaries = duration_boundaries(timeline, novelty, 0.5, 5)
    embedding = recurrence_embedding(distance)
    graph = cdist(embedding, embedding)
    comparisons = segment_distances(graph, boundaries)
    scale = max(float(np.median(graph)), 0.01)
    groups = repeat_groups(comparisons, 0.8 * scale)
    labels = estimated_roles(timeline, boundaries, groups, descriptors)
    group_ids = {int(g): i + 1 for i, g in enumerate(dict.fromkeys(groups.tolist()))}
    hooks = Counter(p["bar"] for p in phrases if p["role"] == "hook" and p["required"])
    sections = []
    for i, (start, end) in enumerate(pairwise(boundaries)):
        matches = []
        for j, (other_start, other_end) in enumerate(pairwise(boundaries)):
            if i == j or groups[i] != groups[j]:
                continue
            match = {
                "section": j + 1,
                "start_bar": other_start + 1,
                "distance": round(float(comparisons[i, j] / scale), 4),
            }
            if phrase_distance is not None:
                width = min(end - start, other_end - other_start)
                left = np.linspace(start, end - 1, width).round().astype(int)
                right = np.linspace(other_start, other_end - 1, width).round().astype(int)
                match["phrase_distance"] = round(float(np.mean(phrase_distance[left, right])), 4)
            matches.append(match)
        label = labels[i]
        if timeline[start]["kind"] != "measure":
            name = timeline[start]["kind"].title()
            label = None
        elif label:
            name = f"{'Pre-chorus' if label == 'prechorus' else label.title()} candidate"
        elif matches:
            name = "Repeated passage candidate"
        else:
            name = f"Section {i + 1}"
        sections.append(
            {
                "name": name,
                "start_bar": start + 1,
                "end_bar": end,
                "start": timeline[start]["start"],
                "end": timeline[end - 1]["end"],
                "evidence": {
                    "repeat_group": group_ids[int(groups[i])],
                    "functional_label": label,
                    "functional_model_sha256": MODEL_SHA256 if len(labels) >= 3 else None,
                    "recurring_hook_bars": sum(bool(hooks[j + 1]) for j in range(start, end)),
                    "boundary_novelty": round(float(novelty[start]), 4),
                    "median_rms_dbfs": round(float(np.median(energies[start:end])), 2),
                    "similar_passages": sorted(matches, key=lambda m: m["distance"])[:4],
                    "recurring_excerpt": recurring_excerpt(distance, start, end),
                    "distance_basis": "within-song normalized spectral recurrence",
                },
            }
        )
    return sections
