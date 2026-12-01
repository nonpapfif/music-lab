"""Version and specify the MIDI-only contexts used in the synthetic oscillator corpus."""

from core import midi_bytes, public_midi

VERSION = "synthetic-osc-v1"
PITCHES = (36, 48, 60)
GATES_MS = (160, 510)


def probe_midi():
    notes = []
    for index, (pitch, gate) in enumerate((p, g) for p in PITCHES for g in GATES_MS):
        onset = 70 + index * 375 + (index // 2) * 185
        notes.append((pitch, onset, onset + gate, 93))
    return midi_bytes(notes, 2980)


CONTEXTS = {"fit": public_midi, "register-gate": probe_midi}
