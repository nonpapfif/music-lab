"""Paired track bootstrap for frozen non-band audio comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

Record = dict[str, Any]


def paired(before: list[Record], after: list[Record], stage: str, group: str) -> Record:
    left = {r["track"]: r[stage][group] for r in before}
    right = {r["track"]: r[stage][group] for r in after}
    if set(left) != set(right) or not left:
        raise ValueError("Paired comparisons must contain the same nonempty track set")
    ids = sorted(left)
    a = np.array([left[key] for key in ids])
    b = np.array([right[key] for key in ids])
    if not np.array_equal(a[:, 0], b[:, 0]):
        raise ValueError("Reference counts changed")

    def f1(values: Any) -> Any:
        return 2 * values[..., 2] / np.maximum(1, values[..., 0] + values[..., 1])

    rng = np.random.default_rng(20261203)
    sample = rng.integers(0, len(a), size=(10000, len(a)))
    macro_diff = f1(b) - f1(a)
    micro_diff = f1(b[sample].sum(axis=1)) - f1(a[sample].sum(axis=1))
    macro_bootstrap = macro_diff[sample].mean(axis=1)
    return {
        "delta_macro_f1": float(macro_diff.mean()),
        "macro_interval": np.percentile(macro_bootstrap, [2.5, 97.5]).tolist(),
        "delta_micro_f1": float(f1(b.sum(axis=0)) - f1(a.sum(axis=0))),
        "micro_interval": np.percentile(micro_diff, [2.5, 97.5]).tolist(),
        "improved": int(np.sum(macro_diff > 0)),
        "declined": int(np.sum(macro_diff < 0)),
        "unchanged": int(np.sum(macro_diff == 0)),
        "track_f1": {key: [float(x), float(y)] for key, x, y in zip(ids, f1(a), f1(b))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before, after = [json.loads(path.read_text()) for path in (args.before, args.after)]
    output = {
        stage: {name: paired(before, after, stage, name) for name in before[0][stage]}
        for stage in ("transcription", "arrangement")
    }
    args.output.write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
