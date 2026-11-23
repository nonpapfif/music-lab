"""Encode the installed Pedalboard JUCE VST3 state container without temporary files."""

import struct
from xml.etree import ElementTree

import numpy as np

ALPHABET = b".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
TABLE = np.frombuffer(ALPHABET, dtype=np.uint8)
INVERSE = np.full(256, 255, dtype=np.uint8)
INVERSE[TABLE] = np.arange(64, dtype=np.uint8)


def encode_component(data):
    source = np.frombuffer(data + bytes(-len(data) % 3), dtype=np.uint8).reshape(-1, 3)
    first, second, third = source.T
    packed = np.empty((len(source), 4), dtype=np.uint8)
    packed[:, 0] = first & 63
    packed[:, 1] = (first >> 6) | ((second & 15) << 2)
    packed[:, 2] = (second >> 4) | ((third & 3) << 4)
    packed[:, 3] = third >> 2
    return str(len(data)).encode() + b"." + TABLE[packed].tobytes()[:(len(data) * 8 + 5) // 6]


def decode_component(text):
    length_text, chunks = text.encode().split(b".", 1)
    length = int(length_text)
    if len(chunks) != (length * 8 + 5) // 6:
        raise ValueError("Invalid encoded JUCE component length")
    codes = INVERSE[np.frombuffer(chunks + b"." * (-len(chunks) % 4), dtype=np.uint8)]
    if np.any(codes == 255):
        raise ValueError("Invalid JUCE component character")
    first, second, third, fourth = codes.reshape(-1, 4).T
    data = np.empty((len(first), 3), dtype=np.uint8)
    data[:, 0] = first | (second << 6)
    data[:, 1] = (second >> 2) | (third << 4)
    data[:, 2] = (third >> 4) | (fourth << 2)
    return data.tobytes()[:length]


def encode_state(native):
    state = encode_component(native)
    xml = (
        b'<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>' + state
        + b"</IComponent><IEditController>" + state + b"</IEditController></VST3PluginState>"
    )
    return b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\0"


def decode_state(data):
    length = struct.unpack_from("<I", data, 4)[0]
    if data[:4] != b"VC2!" or len(data) != length + 9:
        raise ValueError("Unexpected JUCE state format")
    xml = ElementTree.fromstring(data[8:-1])
    component = xml.find("IComponent")
    if xml.tag != "VST3PluginState" or component is None or not component.text:
        raise ValueError("VST3 component state is missing")
    return decode_component(component.text)
