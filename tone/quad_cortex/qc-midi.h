#pragma once
#include <CoreMIDI/CoreMIDI.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static inline int qc_slot_index(const char *slot) {
    size_t length = strlen(slot);
    if (length < 2 || length > 3 || slot[0] < '1' || slot[0] > '9') return -1;
    int bank = slot[0] - '0';
    if (length == 3) {
        if (slot[1] < '0' || slot[1] > '9') return -1;
        bank = bank * 10 + slot[1] - '0';
    }
    char letter = slot[length - 1];
    if (bank > 32 || letter < 'A' || letter > 'H') return -1;
    return (bank - 1) * 8 + letter - 'A';
}

static inline MIDIEndpointRef find_quad_cortex(void) {
    MIDIEndpointRef match = 0;
    for (ItemCount i = 0; i < MIDIGetNumberOfDestinations(); ++i) {
        MIDIEndpointRef endpoint = MIDIGetDestination(i);
        CFStringRef name = NULL;
        if (MIDIObjectGetStringProperty(endpoint, kMIDIPropertyDisplayName, &name) != noErr ||
            name == NULL) {
            continue;
        }
        Boolean found = CFEqual(name, CFSTR("Quad Cortex"));
        CFRelease(name);
        if (found) {
            if (match) {
                fprintf(stderr, "Multiple Quad Cortex MIDI destinations are connected.\n");
                return 0;
            }
            match = endpoint;
        }
    }
    return match;
}

static inline int qc_recall(int index, int scene, bool allow_reference) {
    if (index < 0 || index > 255 || (index == 48 && !allow_reference) ||
        scene < -1 || scene > 7) return 2;
    MIDIEndpointRef destination = find_quad_cortex();
    if (!destination) {
        fprintf(stderr, "Connect one Quad Cortex USB MIDI destination.\n");
        return 1;
    }

    MIDIClientRef client = 0;
    MIDIPortRef port = 0;
    OSStatus status = MIDIClientCreate(CFSTR("Music Lab QC"), NULL, NULL, &client);
    if (status == noErr) {
        status = MIDIOutputPortCreate(client, CFSTR("Preset recall"), &port);
    }
    if (status == noErr) {
        // My Presets, eight slots per bank and 128 presets per MIDI group.
        UInt8 program = (UInt8)(index % 128);
        const UInt32 words[] = {
            MIDI1UPControlChange(0, 0, 0, index / 128),
            MIDI1UPControlChange(0, 0, 32, 1),
            MIDI1UPProgramChange(0, 0, program),
            MIDI1UPControlChange(0, 0, 43, scene < 0 ? 0 : scene)
        };
        MIDIEventList events;
        MIDIEventPacket *packet = MIDIEventListInit(&events, kMIDIProtocol_1_0);
        if (!MIDIEventListAdd(&events, sizeof(events), packet, 0, scene < 0 ? 3 : 4, words)) {
            fprintf(stderr, "Could not prepare the preset message.\n");
            MIDIClientDispose(client);
            return 1;
        }
        status = MIDISendEventList(port, destination, &events);
    }
    if (client) MIDIClientDispose(client);
    if (status != noErr) {
        fprintf(stderr, "CoreMIDI returned error %d.\n", (int)status);
        return 1;
    }
    return 0;
}
