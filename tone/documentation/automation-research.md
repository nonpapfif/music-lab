# MiniFreak automation research

The 2026-11-07 documentation review identified preset management, MIDI Learn, and DAW
automation in MiniFreak V. The standalone app supports preset and bank import/export and
a separate hardware transfer workflow. MIDI Learn assignments can use `.mnfxmidi`.
See [Arturia's MiniFreak V manual](https://www.arturia.com/api/download/products/minifreak-v/manual/minifreak-v_Manual_5_1_0_EN.pdf).

Arturia documents hardware controls including Cutoff CC 74, Resonance CC 71, and
Attack/Decay/Sustain/Release CC 80–83. The listed CC numbers address hardware controls.
CC values use the MIDI 1.0 range of 0–127. Physical-unit conversion and whole-preset
reconstruction need additional evidence. See the
[MiniFreak MIDI implementation chart](https://support.arturia.com/hc/en-us/articles/6316523876764-MiniFreak-MIDI-Implementation-Chart)
and the [MIDI message summary](https://midi.org/summary-of-midi-1-0-messages).

The hardware manual describes exceptions to external CC reception while linked to
MiniFreak V. Check the firmware manual before testing. The documentation reviewed also
left the Program Change bank mapping unresolved for automated switching. See the
[MiniFreak hardware manual](https://www.arturia.com/api/download/products/minifreak/manual/minifreak_Manual_4_0_1_EN.pdf).

An Arturia staff member described hardware preset transfer as proprietary. This project
uses the installed plugin for local analysis and validation. Hardware transfer remains
outside its verified scope. See the [Arturia staff discussion](https://forum.arturia.com/t/backup-presets-minifreak-keyboard-via-midi/5843)
and the [local validation record](validation.md).
