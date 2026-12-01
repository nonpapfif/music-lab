"""Offline AU host using Apple's AVAudioEngine with a fresh graph for each render."""
import hashlib
import plistlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


class NativeHost:
    native_manages_initialization = True

    def __init__(self, component):
        component = Path(component)
        info = plistlib.loads((component/'Contents/Info.plist').read_bytes())
        self.subtype = info['AudioComponents'][0]['subtype']
        self.name = component.stem
        self.executable = Path(__file__).with_name('native_render')
        with self.executable.open('rb') as binary:
            binary_sha256 = hashlib.file_digest(binary, 'sha256').hexdigest()
        self.initialization_evidence = {
            'backend':'Apple AVAudioEngine offline', 'buffer_size':256,
            'native_binary_sha256':binary_sha256,
            'independent_graph_per_render':True,
        }
        self._dir = tempfile.TemporaryDirectory(prefix='neural-native-')
        self.dir = Path(self._dir.name)
        self._requested = None
        self._readback = None

    def _run(self, audio):
        request = '-'
        if self._requested is not None:
            request = str(self.dir/'input.plist')
            (self.dir/'input.plist').write_bytes(self._requested)
        ret = self.dir/'actual.plist'
        source = self.dir/'input.wav' if audio is not None else '-'
        out = self.dir/'output.wav'
        if audio is not None:
            sf.write(source, audio.T, 48000, subtype='FLOAT')
        cmd = [str(self.executable), self.subtype, request, str(ret), str(source), str(out)]
        done = subprocess.run(cmd, capture_output=True, timeout=120)
        if done.returncode:
            raise RuntimeError(f"Native AU exit {done.returncode}: {done.stderr[-900:]!r} {done.stdout[-400:]!r}")
        self._readback = ret.read_bytes()
        if audio is not None:
            arr, sr = sf.read(out, always_2d=True, dtype='float32')
            if sr != 48000 or arr.T.shape != audio.shape:
                raise ValueError('Native AU output format mismatch')
            return np.ascontiguousarray(arr.T)

    @property
    def raw_state(self):
        if self._readback is None:
            self._run(None)
        return self._readback

    @raw_state.setter
    def raw_state(self, value):
        self._requested = value
        self._readback = None

    def process(self, audio, sample_rate, buffer_size, reset):
        if sample_rate != 48000 or buffer_size != 256 or not reset:
            raise ValueError('Native renderer needs 48 kHz, 256 frames, and clean state')
        return self._run(audio)
