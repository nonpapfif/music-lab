#include "qc-midi.h"
#include <stdlib.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "Failed: %s\n", #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

typedef struct {
    int calls;
    int group;
    int program;
    int scene;
} Expected;

static int capture(const MIDIEventList *events, void *context) {
    Expected *expected = context;
    expected->calls++;
    CHECK(events->protocol == kMIDIProtocol_1_0);
    CHECK(events->numPackets == 1);
    const MIDIEventPacket *packet = events->packet;
    CHECK(packet->wordCount == (expected->scene < 0 ? 3 : 4));
    CHECK(packet->words[0] == MIDI1UPControlChange(0, 0, 0, expected->group));
    CHECK(packet->words[1] == MIDI1UPControlChange(0, 0, 32, 1));
    CHECK(packet->words[2] == MIDI1UPProgramChange(0, 0, expected->program));
    if (expected->scene >= 0)
        CHECK(packet->words[3] == MIDI1UPControlChange(0, 0, 43, expected->scene));
    return 0;
}

static void check(const char *slot, bool allow, int group, int program, int scene) {
    Expected expected = {0, group, program, scene};
    int index = qc_slot_index(slot);
    CHECK(qc_dispatch_recall(index, scene, allow, 1u << 3, capture, &expected) == 0);
    CHECK(expected.calls == 1);
}

int main(void) {
    Expected blocked = {0, 0, 0, -1};
    CHECK(qc_dispatch_recall(24, -1, false, 1u << 3, capture, &blocked) == 2);
    CHECK(qc_dispatch_recall(48, -1, false, 0, capture, &blocked) == 2);
    for (int index = 0; index < 48; ++index)
        CHECK(qc_dispatch_recall(index, -1, true, 0, capture, &blocked) == 2);
    CHECK(blocked.calls == 0);
    const QCEndpointCandidate endpoints[] = {{11, 111}, {22, 222}};
    CHECK(qc_select_destination(endpoints, 1, 0) == 11);
    CHECK(qc_select_destination(endpoints, 2, 0) == 0);
    CHECK(qc_select_destination(endpoints, 2, 222) == 22);
    CHECK(qc_select_destination(endpoints, 2, 333) == 0);
    const QCEndpointCandidate duplicate[] = {{11, 111}, {22, 111}};
    CHECK(qc_select_destination(duplicate, 2, 111) == 0);
    const QCEndpointCandidate unknown[] = {{11, 0}};
    CHECK(qc_select_destination(unknown, 1, 0) == 0);
    const QCEndpointCandidate uncertain[] = {{11, 111}, {22, 0}};
    CHECK(qc_select_destination(uncertain, 2, 111) == 0);
    check("8F", false, 0, 61, -1);
    check("7C", false, 0, 50, -1);
    check("7B", false, 0, 49, 7);
    check("4A", true, 0, 24, -1);
    check("7A", true, 0, 48, -1);
    check("17A", false, 1, 0, 2);
    check("32H", false, 1, 127, -1);
}
