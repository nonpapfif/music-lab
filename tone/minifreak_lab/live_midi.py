import argparse
import ctypes
import ctypes.util
import time
from types import TracebackType
from typing import Self

SOURCE_NAME = "Music Lab MIDI"
UTF8 = 0x08000100


def check(value: int, name: str, low: int, high: int) -> int:
    if not low <= value <= high:
        raise ValueError(f"{name} must be {low}-{high}")
    return value


def status(kind: int, channel: int) -> int:
    return kind | (check(channel, "channel", 1, 16) - 1)


def control_change(channel: int, controller: int, value: int) -> bytes:
    data = [check(controller, "controller", 0, 127), check(value, "value", 0, 127)]
    return bytes([status(0xB0, channel), *data])


def program_change(channel: int, program: int) -> bytes:
    return bytes([status(0xC0, channel), check(program, "program", 0, 127)])


def note_on(channel: int, note: int, velocity: int) -> bytes:
    return bytes(
        [status(0x90, channel), check(note, "note", 0, 127), check(velocity, "velocity", 1, 127)]
    )


def note_off(channel: int, note: int) -> bytes:
    return bytes([status(0x80, channel), check(note, "note", 0, 127), 0])


class VirtualSource:
    def __init__(self, name: str = SOURCE_NAME) -> None:
        self.name = name
        self.midi = ctypes.CDLL(ctypes.util.find_library("CoreMIDI") or "CoreMIDI")
        self.core = ctypes.CDLL(ctypes.util.find_library("CoreFoundation") or "CoreFoundation")
        self.core.CFStringCreateWithCString.restype = ctypes.c_void_p
        self.core.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.core.CFRelease.argtypes = [ctypes.c_void_p]
        self.midi.MIDIPacketListInit.restype = ctypes.c_void_p
        self.midi.MIDIPacketListInit.argtypes = [ctypes.c_void_p]
        self.midi.MIDIPacketListAdd.restype = ctypes.c_void_p
        self.midi.MIDIPacketListAdd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_ulong,
            ctypes.c_char_p,
        ]
        self.midi.MIDIClientCreate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.midi.MIDISourceCreate.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.midi.MIDIEndpointDispose.argtypes = [ctypes.c_uint32]
        self.midi.MIDIClientDispose.argtypes = [ctypes.c_uint32]
        self.midi.MIDIReceived.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        self.client = ctypes.c_uint32()
        self.source = ctypes.c_uint32()

    def __enter__(self) -> Self:
        label = self.core.CFStringCreateWithCString(None, self.name.encode(), UTF8)
        try:
            self.raise_on(self.midi.MIDIClientCreate(label, None, None, ctypes.byref(self.client)))
            self.raise_on(self.midi.MIDISourceCreate(self.client, label, ctypes.byref(self.source)))
        finally:
            self.core.CFRelease(label)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self.source.value:
            self.midi.MIDIEndpointDispose(self.source)
        if self.client.value:
            self.midi.MIDIClientDispose(self.client)

    @staticmethod
    def raise_on(code: int) -> None:
        if code:
            raise OSError(f"CoreMIDI error {code}")

    def send(self, message: bytes) -> None:
        buffer = ctypes.create_string_buffer(1024)
        packet = self.midi.MIDIPacketListInit(buffer)
        packet = self.midi.MIDIPacketListAdd(buffer, 1024, packet, 0, len(message), message)
        if not packet:
            raise OSError("MIDI packet list is full")
        self.raise_on(self.midi.MIDIReceived(self.source, buffer))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m minifreak_lab.live_midi")
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--name", default=SOURCE_NAME)
    parser.add_argument("--settle", type=float, default=1.0)
    commands = parser.add_subparsers(dest="command", required=True)
    cc = commands.add_parser("cc")
    cc.add_argument("controller", type=int)
    cc.add_argument("value", type=int)
    program = commands.add_parser("pc")
    program.add_argument("program", type=int)
    note = commands.add_parser("note")
    note.add_argument("note", type=int)
    note.add_argument("--velocity", type=int, default=100)
    note.add_argument("--duration", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.command == "cc":
        first, last, hold = control_change(args.channel, args.controller, args.value), None, 0.0
    elif args.command == "pc":
        first, last, hold = program_change(args.channel, args.program), None, 0.0
    else:
        first = note_on(args.channel, args.note, args.velocity)
        last, hold = note_off(args.channel, args.note), args.duration
    with VirtualSource(args.name) as source:
        time.sleep(args.settle)
        source.send(first)
        if last:
            time.sleep(hold)
            source.send(last)
        time.sleep(0.3)
    print(f"sent {args.command} on channel {args.channel} via '{args.name}'")


if __name__ == "__main__":
    main()
