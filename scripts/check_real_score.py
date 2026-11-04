"""Compare real audio note candidates with fixed independent model estimates."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from score_pilot_candidate import select_notes

ONSET_SECONDS = 0.08
MINIMUM_PRECISION = 0.70
MINIMUM_RECALL = 0.60
MINIMUM_NOTES = 10
MINIMUM_DURATION = 0.05
REFERENCES = {'guitar': 'tabcnn/notes.json', 'keyboard': 'keyboard-reference.json'}


def validate(notes: list[dict], duration: float) -> None:
    for note in notes:
        pitch, start, end = note['pitch'], note['start_seconds'], note['end_seconds']
        if (type(pitch) is not int or not 0 <= pitch <= 127 or not math.isfinite(start)
                or not math.isfinite(end) or not 0 <= start < end <= duration + 1e-6):
            raise ValueError('Invalid candidate pitch or timing')


def load_notes(path: Path, duration: float) -> list[dict]:
    notes = []
    for raw in json.loads(path.read_text())['notes']:
        start = max(0, raw['start_seconds'])
        end = min(duration, raw['end_seconds'])
        if end > start:
            notes.append({'pitch': raw['pitch'], 'start_seconds': start, 'end_seconds': end})
    validate(notes, duration)
    return notes


def matches(candidate: list[dict], reference: list[dict]) -> dict[int, int]:
    by_pitch: dict[int, list[int]] = defaultdict(list)
    for index, note in enumerate(reference):
        by_pitch[note['pitch']].append(index)
    options: dict[int, list[int]] = {}
    for index, note in enumerate(candidate):
        start, end = note['start_seconds'], note['end_seconds']
        eligible = []
        for other in by_pitch[note['pitch']]:
            ref_start = reference[other]['start_seconds']
            ref_end = reference[other]['end_seconds']
            overlap = min(end, ref_end) - max(start, ref_start)
            if abs(start - ref_start) <= ONSET_SECONDS and overlap >= 0.5 * min(
                end - start, ref_end - ref_start,
            ):
                eligible.append(other)
        options[index] = sorted(eligible, key=lambda other: abs(
            start - reference[other]['start_seconds'],
        ))

    assigned: dict[int, int] = {}

    def assign(index: int, visited: set[int]) -> bool:
        for other in options[index]:
            if other in visited:
                continue
            visited.add(other)
            if other not in assigned or assign(assigned[other], visited):
                assigned[other] = index
                return True
        return False

    for index in options:
        assign(index, set())
    return {candidate_index: ref_index for ref_index, candidate_index in assigned.items()}


def comparison(candidate: list[dict], reference: list[dict], details: bool) -> dict:
    matched = matches(candidate, reference)
    precision = len(matched) / len(candidate) if candidate else 0
    recall = len(matched) / len(reference) if reference else 0
    passed = (len(reference) >= MINIMUM_NOTES and precision >= MINIMUM_PRECISION
              and recall >= MINIMUM_RECALL)
    errors = [abs(candidate[i]['start_seconds'] - reference[j]['start_seconds']) * 1000
              for i, j in matched.items()]
    result = {'candidate_notes': len(candidate), 'reference_notes': len(reference),
              'matches': len(matched), 'precision': round(precision, 4),
              'recall': round(recall, 4), 'passed': passed,
              'median_onset_error_ms': round(statistics.median(errors), 2) if errors else None}
    if details:
        result['unmatched_candidate_sample'] = [note for i, note in enumerate(candidate)
                                               if i not in matched][:5]
        matched_reference = set(matched.values())
        result['unmatched_reference_sample'] = [note for i, note in enumerate(reference)
                                               if i not in matched_reference][:5]
    return result


def evaluate(run: Path, output: Path) -> dict:
    metadata = json.loads((run / 'recording.json').read_text())
    if metadata['windows_seconds'].keys() != {'calibration', 'holdout'}:
        raise ValueError('Expected the frozen calibration and holdout windows')
    parts = {}
    for window, (start, end) in metadata['windows_seconds'].items():
        directory = run / 'inputs' / window
        parts[window] = {}
        for part, reference_name in REFERENCES.items():
            primary = load_notes(directory / f'{part}-primary.json', end - start)
            reference = [note for note in load_notes(directory / reference_name, end - start)
                         if note['end_seconds'] - note['start_seconds'] >= MINIMUM_DURATION]
            alternate = (load_notes(directory / 'guitar-alternate.json', end - start)
                         if part == 'guitar' else [])
            selected = select_notes(part, primary, alternate)
            validate(selected, end - start)
            result = comparison(selected, reference, details=window == 'calibration')
            if alternate and window == 'calibration':
                result['alternate_model'] = comparison(alternate, reference, details=False)
                result['unchanged_event_pool_recall'] = comparison(
                    primary + alternate, reference, details=False,
                )['recall']
            parts[window][part] = result
            (output / f'{window}-{part}-notes.json').write_text(json.dumps(selected, indent=2))
    return {'basis': 'independent model agreement on aligned stems', 'parts': parts,
            'criteria': {'onset_seconds': ONSET_SECONDS, 'precision': MINIMUM_PRECISION,
                         'recall': MINIMUM_RECALL, 'minimum_reference_notes': MINIMUM_NOTES},
            'passed': all(result['passed'] for window in parts.values()
                          for result in window.values()), 'listening_verified': False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    report = evaluate(args.run, args.output)
    print(json.dumps(report, sort_keys=True))
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
