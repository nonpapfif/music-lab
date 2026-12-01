# Learn from controlled preset comparisons

Generate local examples from the project root.

```sh
uv run python -m minifreak_lab basics --out outputs/basics
uv run python -m minifreak_lab study Nioukoto --out outputs/study-nioukoto
uv run python -m minifreak_lab study 'First Contact' --out outputs/study-first-contact
```

1. Listen to different oscillator models at the same pitch and velocity. Consider the
   oscillator routing before comparing one oscillator in isolation.
2. Change only Cutoff and describe what the filter removes. Use the
   [filter exercise](lessons/01-filter.md) to reproduce the comparison.
3. Compare envelope shape with fixed oscillator and filter settings. Attack controls the
   rise, Decay the move toward Sustain, and Release the fall after note-off. Sustain is a level.
4. Compare the dry reference with one effect at a time. Keep playback gain fixed.
5. Compare Nioukoto with its reverb disabled. In First Contact, compare each active effect
   separately to hear the SuperUnison, Delay, and Reverb contributions.
6. Describe the role, brightness, envelope, motion, and space of the target. Start with a
   nearby preset and record one change at a time in the [patch notes](patch-notes/template.md).

Renders may vary with free-running modulation and plugin randomness. Record what you heard
separately from parameter observations. See the
[Arturia tutorials](https://support.arturia.com/hc/en-us/articles/6307268298652-MiniFreak-Tutorials).
