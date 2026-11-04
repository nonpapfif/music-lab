from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING
from xml.etree.ElementTree import SubElement

if TYPE_CHECKING:
    from music21.stream import Part, Score

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def features(source: Path, target: Path) -> None:
    import librosa
    import numpy as np

    y, rate = librosa.load(source, sr=22050, mono=True)
    onset = librosa.onset.onset_strength(y=y, sr=rate)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=rate)
    centroid = librosa.feature.spectral_centroid(y=y, sr=rate)[0]
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=rate)
    sections = []
    for start in range(0, int(len(y) / rate) + 1, 10):
        selected = (times >= start) & (times < start + 10)
        if selected.any():
            sections.append({'start_seconds': start,
                             'rms': float(np.mean(rms[selected])),
                             'spectral_centroid_hz': float(np.mean(centroid[selected]))})
    write(target, {'duration_seconds': len(y) / rate, 'mono_measurement_rate': rate,
                   'estimated_bpm': float(np.asarray(tempo).reshape(-1)[0]),
                   'beat_candidates_seconds': librosa.frames_to_time(beats, sr=rate).tolist(),
                   'sections': sections, 'meter_verified': False,
                   'limitation': 'Energy and centroid do not identify an effect or instrument.'})


def transcribe(source: Path, target: Path, part: str) -> None:
    import torch
    sys.path.insert(0, str(ROOT / 'vendor/tsumugi'))
    from instrument_agnostic_amt.amt.cli.infer import _load_model_and_settings
    from instrument_agnostic_amt.amt.inference.audio import load_audio
    from instrument_agnostic_amt.amt.inference.windowed import decode_notes
    from instrument_agnostic_amt.taxonomy.instrument_classes import (
        get_instrument_class_id_by_name,
    )

    families = {
        'guitar': ('guitar_v1_5', ['acoustic_guitar', 'electric_guitar_clean',
                                  'distorted_guitar', 'electric_guitar_muted',
                                  'guitar_harmonics']),
        'bass': ('bass_v2', ['electric_bass', 'acoustic_bass', 'synth_bass']),
        'drums': ('drums_v1_5', ['drums']),
        'keyboard': ('other_v1_5', ['piano', 'electric_piano', 'organ',
                                   'synth_pad', 'synth_lead', 'strings']),
        'organ': ('other_v1_5', ['organ', 'electric_piano']),
        'strings': ('other_v1_5', ['strings']),
    }
    if part not in families:
        raise ValueError('Unsupported transcription part')
    if target.exists():
        return
    name, instruments = families[part]
    device = torch.device('mps' if torch.backends.mps.is_available() else
                          'cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model, cfg, settings = _load_model_and_settings(
        ROOT / 'models/transcription' / f'{name}.pth', device=device,
        window_ms_override=None, stride_ms_override=None, track_batch_size_override=None)
    selected = replace(settings, disable_tqdm=True, allowed_instrument_ids=tuple(
        get_instrument_class_id_by_name(name) for name in instruments))
    waveform = load_audio(source, target_sample_rate=int(cfg.sample_rate))
    notes, stats = decode_notes(model, cfg, waveform, instrument_filter_id=None,
                                device=device, amp_enabled=False, amp_dtype=torch.float16,
                                settings=selected, velocity=80)
    events = []
    for note in notes:
        data = asdict(note)
        events.append({'pitch': int(note.pitch),
                       'start_seconds': data['start_sample'] / cfg.sample_rate,
                       'end_seconds': data['end_sample'] / cfg.sample_rate,
                       'instrument_id': int(note.instrument_id)})
    write(target, {'status': 'machine_candidates', 'source': str(source),
                   'device': str(device), 'notes': events, 'stats': stats})


def lily_pitch(midi: int) -> str:
    names = ['c', 'cis', 'd', 'ees', 'e', 'f', 'fis', 'g', 'aes', 'a', 'bes', 'b']
    octave = midi // 12 - 4
    return names[midi % 12] + ("'" * octave if octave >= 0 else ',' * -octave)


def lily_events(events: list[dict], hand: str, length: float, *, tablature: bool = False) -> str:
    items = []
    cursor = 0.0

    def emit(pitches: list[str], beats: float) -> str:
        ratio = Fraction(beats).limit_denominator(64) / 4
        pitch = '<' + ' '.join(pitches) + '>' if pitches else 'r'
        return f'{pitch}1*{ratio.numerator}/{ratio.denominator}'

    for event in sorted((e for e in events if e['hand'] == hand),
                        key=lambda e: e['start_beat']):
        if event['start_beat'] > cursor:
            items.append(emit([], event['start_beat'] - cursor))
        pitches = [lily_pitch(pitch) for pitch in event['pitches']]
        if tablature and pitches:
            pitches = [f'{pitch}\\{string}' for pitch, string in
                       zip(pitches, event['strings'], strict=True)]
        items.append(emit(pitches, event['duration_beats']))
        cursor = event['start_beat'] + event['duration_beats']
    if cursor < length:
        items.append(emit([], length - cursor))
    return ' '.join(items)


def write_tab_musicxml(score: Score, staff: Part, target: Path) -> None:
    from music21 import chord
    from music21.musicxml.m21ToXml import ScoreExporter

    positions: dict[str, tuple[int, int]] = {}
    for event in staff.recurse().notes:
        notes = event.notes if isinstance(event, chord.Chord) else (event,)
        for note in notes:
            note.id = f'tab-{len(positions)}'
            positions[note.id] = note.editorial.tab_position

    # music21 exports chord-level technical marks on the first note only.
    # A note split during XML export can use the same position for each fragment.
    exporter = ScoreExporter(score)
    root = exporter.parse()
    exported = set()
    for note in root.findall('./part/measure/note[pitch]'):
        note_id = note.attrib.pop('id')
        string, fret = positions[note_id]
        exported.add(note_id)
        notations = note.find('notations')
        if notations is None:
            notations = SubElement(note, 'notations')
        technical = SubElement(notations, 'technical')
        SubElement(technical, 'string').text = str(string)
        SubElement(technical, 'fret').text = str(fret)
    if exported != positions.keys():
        raise ValueError('MusicXML export lost tablature notes')
    target.write_bytes(exporter.asBytes())


def engrave(folder: Path, target: Path) -> None:
    import imageio_ffmpeg
    import music21 as m21
    import pretty_midi
    import soundfile as sf

    paths = sorted(folder.glob('section-*.json'))
    if not paths:
        raise ValueError('No validated score sections exist')
    guitar = folder.name.startswith('guitar')
    tablature = guitar or folder.name == 'bass'
    score = m21.stream.Score()
    combined_midi = pretty_midi.PrettyMIDI()
    part_type = m21.stream.PartStaff if folder.name == 'keyboard' else m21.stream.Part
    right = part_type(id='right')
    left = part_type(id='left')
    right.partName = folder.name
    left.partName = 'left hand'
    midi_right = pretty_midi.Instrument(0, is_drum=folder.name == 'drums')
    midi_left = pretty_midi.Instrument(0)
    cursor = 0.0
    lily = ['\\version "2.26.0"', '\\header { title = "Performance reduction draft" }']
    for path in paths:
        data = json.loads(path.read_text())
        bpm = data['bpm']
        events = data['events']
        seconds = 60 / bpm
        length = max(e['start_beat'] + e['duration_beats'] for e in events)
        # Section boundaries remain explicit; no false continuous bar numbering.
        text = f'Source {data["source_offset_seconds"]:.1f}s - unverified meter'
        for staff in [right, left]:
            staff.insert(cursor, m21.expressions.TextExpression(text))
            staff.insert(cursor, m21.meter.TimeSignature(data['meter']))
            staff.insert(cursor, m21.tempo.MetronomeMark(number=bpm))
        for event in events:
            pitches = event['pitches']
            if not pitches:
                continue
            notes = [m21.note.Note(pitch) for pitch in pitches]
            if tablature:
                for note, string, fret in zip(
                    notes, event['strings'], event['frets'], strict=True,
                ):
                    note.editorial.tab_position = (string, fret)
            obj = notes[0] if len(notes) == 1 else m21.chord.Chord(notes)
            obj.quarterLength = Fraction(event['duration_beats']).limit_denominator(64)
            staff = left if event['hand'] == 'left' else right
            staff.insert(cursor + event['start_beat'], obj)
            midi_staff = midi_left if event['hand'] == 'left' else midi_right
            for pitch in pitches:
                midi_staff.notes.append(pretty_midi.Note(
                    80, pitch, data['source_offset_seconds'] + event['start_beat'] * seconds,
                    data['source_offset_seconds'] +
                    (event['start_beat'] + event['duration_beats']) * seconds))
        caption = text.replace('"', '')
        hands = ['right', 'left'] if folder.name == 'keyboard' else ['single']
        staves = []
        for hand in hands:
            clef = 'bass' if hand == 'left' or folder.name == 'bass' else \
                '"treble_8"' if guitar else 'treble'
            # Free bar layout makes unresolved segment boundaries visible.
            body = lily_events(events, hand, length)
            staves.append(f'\\new Staff {{ \\clef {clef} \\cadenzaOn '
                           f'\\mark \\markup "{caption}" \\tempo 4 = {bpm:g} {body} }}')
        if tablature:
            tuning = 'guitar-tuning' if guitar else 'bass-tuning'
            body = lily_events(events, 'single', length, tablature=True)
            staves.append(f'\\new TabStaff \\with {{ stringTunings = #{tuning} }} '
                          f'{{ \\cadenzaOn {body} }}')
        lily.append('\\score { << ' + ' '.join(staves) + ' >> \\layout { } }')
        cursor += length
    score.insert(0, right)
    if tablature:
        right.makeRests(refStreamOrTimeRange=(0, cursor), fillGaps=True, inPlace=True)
    if folder.name == 'keyboard':
        score.insert(0, left)
        for staff in [right, left]:
            staff.makeRests(refStreamOrTimeRange=(0, cursor), fillGaps=True, inPlace=True)
        score.insert(0, m21.layout.StaffGroup(
            [right, left], name=folder.name, symbol='brace', barTogether=True))
    score.makeNotation(inPlace=True)
    if tablature:
        write_tab_musicxml(score, right, target)
    else:
        score.write('musicxml', fp=str(target))
    combined_midi.instruments = [midi_right, midi_left]
    combined_midi.write(str(folder / 'guide.mid'))
    sf.write(folder / 'guide.wav', combined_midi.synthesize(fs=22050), 22050)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-y',
                    '-i', str(folder / 'guide.wav'), '-c:a', 'libmp3lame', '-b:a', '320k',
                    str(folder / 'guide.mp3')], check=True)
    (folder / 'score.ly').write_text('\n'.join(lily))
    compiler = ROOT / 'tools/lilypond/bin/lilypond'
    if compiler.exists():
        subprocess.run([str(compiler), '-o', str(folder / 'score'),
                        str(folder / 'score.ly')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['features', 'transcribe', 'engrave'])
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--part', default='keyboard')
    args = parser.parse_args()
    if args.action == 'features':
        features(args.input, args.output)
    elif args.action == 'transcribe':
        transcribe(args.input, args.output, args.part)
    else:
        engrave(args.input, args.output)
