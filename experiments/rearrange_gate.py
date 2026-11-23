"""Publish the evidence requirement for comparing real arrangement alternatives."""

import json

if __name__ == "__main__":
    print(json.dumps({
        "outcome": "blocked",
        "reason": "need_reviewed_source_bars_and_at_tempo_player_comparison",
    }))
