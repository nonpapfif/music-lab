#pragma once
#include <CoreMIDI/CoreMIDI.h>
#include <stdbool.h>
#include <stdlib.h>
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

// My Presets group 0: standard 7A is PC 48; hybrid top-row 7A is PC 24.
static inline bool qc_reference_index(int index) {
    return index == 24 || index == 48;
}

static inline bool qc_slot_allowed(int index, bool allow_reference, uint32_t allowed_banks) {
    return index >= 0 && index <= 255 &&
        (!qc_reference_index(index) || allow_reference) &&
        (index >= 48 || (allowed_banks & (1u << (index / 8))));
}

typedef int (*QCRecallSender)(const MIDIEventList *events, void *context);

static inline int qc_dispatch_recall(int index, int scene, bool allow_reference,
                                     uint32_t allowed_banks, QCRecallSender sender, void *context) {
    if (!qc_slot_allowed(index, allow_reference, allowed_banks) ||
        scene < -1 || scene > 7) return 2;
    const UInt32 words[] = {
        MIDI1UPControlChange(0, 0, 0, index / 128),
        MIDI1UPControlChange(0, 0, 32, 1),
        MIDI1UPProgramChange(0, 0, index % 128),
        MIDI1UPControlChange(0, 0, 43, scene < 0 ? 0 : scene)
    };
    MIDIEventList events;
    MIDIEventPacket *packet = MIDIEventListInit(&events, kMIDIProtocol_1_0);
    if (!MIDIEventListAdd(&events, sizeof(events), packet, 0, scene < 0 ? 3 : 4, words)) {
        fprintf(stderr, "Could not prepare the preset message.\n");
        return 1;
    }
    return sender(&events, context);
}

typedef struct {
    MIDIEndpointRef endpoint;
    MIDIUniqueID uid;
    char name[128];
} QCEndpointCandidate;

// UID 0 means no explicit selection. Ambiguous endpoints or missing IDs fail closed.
static inline MIDIEndpointRef qc_select_destination(
    const QCEndpointCandidate *candidates, size_t count, MIDIUniqueID uid
) {
    MIDIEndpointRef match = 0;
    if (!uid && count != 1) return 0;
    for (size_t i = 0; i < count; ++i) {
        if (!candidates[i].uid) return 0;
        if (uid && candidates[i].uid != uid) continue;
        if (match) return 0;
        match = candidates[i].endpoint;
    }
    return match;
}

typedef struct {
    MIDIUniqueID uid;
    char *error;
    size_t error_size;
} QCRecallDestination;

static inline MIDIEndpointRef find_quad_cortex(QCRecallDestination *selection) {
    ItemCount total = MIDIGetNumberOfDestinations();
    QCEndpointCandidate *candidates = calloc(total ? total : 1, sizeof(*candidates));
    if (!candidates) return 0;
    size_t count = 0;
    bool unknown = false;
    for (ItemCount i = 0; i < total; ++i) {
        MIDIEndpointRef endpoint = MIDIGetDestination(i);
        CFStringRef name = NULL;
        char display[128] = "unknown display name";
        bool named = MIDIObjectGetStringProperty(endpoint, kMIDIPropertyDisplayName, &name) == noErr
            && name != NULL
            && CFStringGetCString(name, display, sizeof(display), kCFStringEncodingUTF8)
            && display[0] != '\0';
        bool stock = named && CFEqual(name, CFSTR("Quad Cortex"));
        if (name) CFRelease(name);
        if (!named) {
            unknown = true;
            snprintf(display, sizeof(display), "unknown display name");
        }
        // A caller-assigned UID may identify a custom-named endpoint.
        if (named && !selection->uid && !stock) continue;
        SInt32 offline = 0;
        if (MIDIObjectGetIntegerProperty(endpoint, kMIDIPropertyOffline, &offline) != noErr) {
            unknown = true;
        } else if (offline && named) {
            continue;
        }
        MIDIUniqueID uid = 0;
        if (MIDIObjectGetIntegerProperty(endpoint, kMIDIPropertyUniqueID, &uid) != noErr) uid = 0;
        candidates[count].endpoint = endpoint;
        candidates[count].uid = uid;
        snprintf(candidates[count].name, sizeof(candidates[count].name), "%s", display);
        ++count;
    }
    MIDIEndpointRef match = unknown ? 0 : qc_select_destination(candidates, count, selection->uid);
    if (!match) {
        size_t used = 0;
        const char *message = "Cannot identify one online Quad Cortex MIDI destination. "
                              "Use --midi-uid only after identifying the correct endpoint.";
        fprintf(stderr, "%s\n", message);
        if (selection->error_size) {
            int written = snprintf(selection->error, selection->error_size, "%s", message);
            if (written > 0) used = (size_t)written;
        }
        for (size_t i = 0; i < count; ++i) {
            char candidate[160];
            if (candidates[i].uid) {
                snprintf(candidate, sizeof(candidate), "%s (uid=%d)",
                         candidates[i].name, (int)candidates[i].uid);
            } else {
                snprintf(candidate, sizeof(candidate), "%s (uid unknown)", candidates[i].name);
            }
            fprintf(stderr, "%s\n", candidate);
            if (used < selection->error_size) {
                int written = snprintf(selection->error + used, selection->error_size - used,
                                       " %s", candidate);
                if (written > 0) used += (size_t)written;
            }
        }
    }
    free(candidates);
    return match;
}

static inline int qc_send_events(const MIDIEventList *events, void *context) {
    QCRecallDestination *selection = context;
    MIDIEndpointRef destination = find_quad_cortex(selection);
    if (!destination) return 1;

    MIDIClientRef client = 0;
    MIDIPortRef port = 0;
    OSStatus status = MIDIClientCreate(CFSTR("Music Lab QC"), NULL, NULL, &client);
    if (status == noErr) {
        status = MIDIOutputPortCreate(client, CFSTR("Preset recall"), &port);
    }
    if (status == noErr) {
        status = MIDISendEventList(port, destination, events);
    }
    if (client) MIDIClientDispose(client);
    if (status != noErr) {
        fprintf(stderr, "CoreMIDI returned error %d.\n", (int)status);
        return 1;
    }
    return 0;
}

static inline int qc_recall(
    int index, int scene, bool allow_reference, uint32_t allowed_banks, MIDIUniqueID uid,
    char *error, size_t error_size
) {
    if (error_size) error[0] = '\0';
    QCRecallDestination selection = {uid, error, error_size};
    return qc_dispatch_recall(index, scene, allow_reference, allowed_banks,
                              qc_send_events, &selection);
}
