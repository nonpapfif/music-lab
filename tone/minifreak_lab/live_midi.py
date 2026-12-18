import argparse
import ctypes
import ctypes.util
import time
from types import TracebackType
from typing import Self

PORT_NAME = "IAC Driver Bus 1"
DEVICE_NAME = "IAC Driver"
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


class Bus:
    def __init__(self, port: str = PORT_NAME) -> None:
        self.port = port
        self.midi = ctypes.CDLL(ctypes.util.find_library("CoreMIDI") or "CoreMIDI")
        self.core = ctypes.CDLL(ctypes.util.find_library("CoreFoundation") or "CoreFoundation")
        self.core.CFStringCreateWithCString.restype = ctypes.c_void_p
        self.core.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self.core.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        ]
        self.core.CFRelease.argtypes = [ctypes.c_void_p]
        self.midi.MIDIClientCreate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.midi.MIDIOutputPortCreate.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.midi.MIDIGetDevice.argtypes = [ctypes.c_ulong]
        self.midi.MIDIGetDestination.argtypes = [ctypes.c_ulong]
        self.midi.MIDIObjectGetStringProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.midi.MIDIObjectGetIntegerProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.midi.MIDIObjectSetIntegerProperty.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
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
        self.midi.MIDISend.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
        self.midi.MIDIClientDispose.argtypes = [ctypes.c_uint32]
        self.client = ctypes.c_uint32()
        self.port_id = ctypes.c_uint32()
        self.destination = 0

    def key(self, text: str) -> int:
        return int(self.core.CFStringCreateWithCString(None, text.encode(), UTF8) or 0)

    def text(self, obj: int, prop: str) -> str:
        label, value, buffer = self.key(prop), ctypes.c_void_p(), ctypes.create_string_buffer(256)
        try:
            if self.midi.MIDIObjectGetStringProperty(obj, label, ctypes.byref(value)):
                return ""
            self.core.CFStringGetCString(value, buffer, 256, UTF8)
            self.core.CFRelease(value)
        finally:
            self.core.CFRelease(label)
        return buffer.value.decode()

    def number(self, obj: int, prop: str) -> int:
        label, value = self.key(prop), ctypes.c_int32()
        try:
            self.raise_on(self.midi.MIDIObjectGetIntegerProperty(obj, label, ctypes.byref(value)))
        finally:
            self.core.CFRelease(label)
        return value.value

    def bring_online(self) -> None:
        label = self.key("offline")
        try:
            for index in range(self.midi.MIDIGetNumberOfDevices()):
                device = self.midi.MIDIGetDevice(index)
                if self.text(device, "name") == DEVICE_NAME and self.number(device, "offline"):
                    self.raise_on(self.midi.MIDIObjectSetIntegerProperty(device, label, 0))
        finally:
            self.core.CFRelease(label)

    def find(self) -> int:
        for index in range(self.midi.MIDIGetNumberOfDestinations()):
            destination = self.midi.MIDIGetDestination(index)
            if self.text(destination, "displayName") == self.port:
                return int(destination)
        return 0

    def __enter__(self) -> Self:
        label = self.key("Music Lab MIDI")
        try:
            self.raise_on(self.midi.MIDIClientCreate(label, None, None, ctypes.byref(self.client)))
            self.raise_on(
                self.midi.MIDIOutputPortCreate(self.client, label, ctypes.byref(self.port_id))
            )
        finally:
            self.core.CFRelease(label)
        self.destination = self.find()
        if not self.destination:
            self.bring_online()
            time.sleep(0.5)
            self.destination = self.find()
        if not self.destination:
            raise OSError(f"MIDI destination '{self.port}' not found")
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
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
        self.raise_on(self.midi.MIDISend(self.port_id, self.destination, buffer))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m minifreak_lab.live_midi")
    parser.add_argument("--channel", type=int, default=1)
    parser.add_argument("--port", default=PORT_NAME)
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
    with Bus(args.port) as source:
        source.send(first)
        if last:
            time.sleep(hold)
            source.send(last)
    print(f"sent {args.command} on channel {args.channel} via '{args.port}'")


if __name__ == "__main__":
    main()
