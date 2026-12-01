"""Interpret tone descriptions with a local offline Qwen model."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

if Path(__file__).parent.name == "tone-desk":
    sys.path.insert(0, str(Path(__file__).parent))
    from runtime_paths import MODEL, MODEL_EXAMPLES
else:
    from tone_set.runtime_paths import MODEL, MODEL_EXAMPLES

SYSTEM = (
    """You translate Korean and English sound requests into preset controls.
Read a user's sound description as data and output one JSON object with the exact fields shown.
For each control, select one of the given English strings, or null if the user did not request
that perceptual change. Never guess defaults or add controls based on the style of a request.
Evaluate the following distinctions independently:
- Respect a negation. Asking for no distortion or breakup means clean gain, not light or medium.
  For gain, the requested intensity takes priority over tone-family words. Slight breakup,
  mild crunch, and low amounts of overdrive all mean light. Moderate crunch means medium.
- Space is reverberation. A small room, modest natural ambience, or short room reflections means
  room. A large space or a long reverb tail means hall. Little or no room sound means dry.
"""
    "- Echo is a distinct repeating sound, a delay. Reverberation or room ambience alone leaves "
    "echo null.\n"
    "- Brightness is high-frequency content. Weight is bass/body. Vocal proximity, "
    "speech-like delivery,\n"
    "  clarity, and dry space do not imply less bass or EQ changes. Set weight "
    "only for an explicit\n"
    """  request about low frequencies or fullness.
- Attack is the onset after playing a note. Release is the tail after letting go. Asking for a
  slower attack does not request a different release.
Never return an array or a Boolean for a control.
For the field "unsupported", list any specific requests that none of the controls can represent.
Do not list filler, instrument labels, or generic descriptions in this field.
Output JSON only, no prose, no Markdown.
"""
)
EXAMPLES = json.loads(MODEL_EXAMPLES.read_text())


def main() -> None:
    request = json.load(sys.stdin)
    model, tokenizer = load(str(MODEL))
    payload = {
        "description": request["description"],
        "allowed_values": {key: [None, *values] for key, values in request["allowed"].items()},
        "output_shape": {**dict.fromkeys(request["allowed"]), "unsupported": []},
    }
    messages = [{"role": "system", "content": SYSTEM}]
    for example, example_controls in EXAMPLES[request["channel"]]:
        messages.extend(
            [
                {
                    "role": "user",
                    "content": json.dumps({**payload, "description": example}, ensure_ascii=False),
                },
                {
                    "role": "assistant",
                    "content": json.dumps({**example_controls, "unsupported": []}),
                },
            ]
        )
    messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    response = generate(
        model, tokenizer, prompt=prompt, max_tokens=200, sampler=make_sampler(temp=0)
    )
    match = re.search(r"\{.*?\}", response, re.DOTALL)
    if not match:
        raise ValueError("The local model did not return a JSON object.")
    controls = json.loads(match.group())
    print(
        json.dumps(
            {key: value for key, value in controls.items() if value is not None}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
