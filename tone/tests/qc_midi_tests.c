#include <CoreMIDI/CoreMIDI.h>
#include <stdbool.h>
#define kMIDIPropertyDisplayName CFSTR("display")
#define kMIDIPropertyOffline CFSTR("offline")
#define kMIDIPropertyUniqueID CFSTR("uid")

static const char *names[3];
static MIDIUniqueID uids[3];
static SInt32 offline[3];
static ItemCount endpoint_count;
static unsigned sent;
static MIDIEndpointRef last_destination;
static OSStatus fake_client(CFStringRef name, MIDINotifyProc notify, void *ref, MIDIClientRef *out) {
    (void)name; (void)notify; (void)ref; *out = 1; return noErr;
}
static OSStatus fake_port(MIDIClientRef client, CFStringRef name, MIDIPortRef *out) {
    (void)client; (void)name; *out = 1; return noErr;
}
static OSStatus fake_send(MIDIPortRef port, MIDIEndpointRef endpoint, const MIDIEventList *events) {
    (void)port; (void)events; ++sent; last_destination = endpoint; return noErr;
}
static OSStatus fake_dispose(MIDIClientRef client) { (void)client; return noErr; }

static ItemCount fake_count(void) { return endpoint_count; }
static MIDIEndpointRef fake_destination(ItemCount index) { return (MIDIEndpointRef)(index + 1); }
static OSStatus fake_string(MIDIObjectRef endpoint, CFStringRef property, CFStringRef *value) {
    if (!CFEqual(property, kMIDIPropertyDisplayName) || !names[endpoint - 1]) return -1;
    *value = CFStringCreateWithCString(NULL, names[endpoint - 1], kCFStringEncodingUTF8);
    return noErr;
}
static OSStatus fake_integer(MIDIObjectRef endpoint, CFStringRef property, SInt32 *value) {
    if (CFEqual(property, kMIDIPropertyOffline)) *value = offline[endpoint - 1];
    else if (CFEqual(property, kMIDIPropertyUniqueID)) *value = uids[endpoint - 1];
    else return -1;
    return noErr;
}
#define MIDIGetNumberOfDestinations fake_count
#define MIDIGetDestination fake_destination
#define MIDIObjectGetStringProperty fake_string
#define MIDIObjectGetIntegerProperty fake_integer
#define MIDIClientCreate fake_client
#define MIDIOutputPortCreate fake_port
#define MIDISendEventList fake_send
#define MIDIClientDispose fake_dispose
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
    for (int bank = 0; bank < 6; ++bank)
        for (int index = 0; index < 48; ++index)
            if (index / 8 != bank)
                CHECK(qc_dispatch_recall(index, -1, true, 1u << bank, capture, &blocked) == 2);
    CHECK(blocked.calls == 0);

    char error[4096] = {0};
    QCRecallDestination implicit = {0, error, sizeof(error)};
    QCRecallDestination explicit_uid = {222, error, sizeof(error)};
    endpoint_count = 2;
    names[0] = "Quad Cortex";
    names[1] = NULL;
    uids[0] = 111;
    uids[1] = 222;
    CHECK(find_quad_cortex(&implicit) == 0);
    CHECK(strstr(error, "unknown display name") != NULL);
    CHECK(find_quad_cortex(&explicit_uid) == 0);
    names[1] = "";
    CHECK(find_quad_cortex(&implicit) == 0);
    CHECK(find_quad_cortex(&explicit_uid) == 0);
    names[1] = "Custom QC";
    CHECK(find_quad_cortex(&implicit) == 1);
    CHECK(find_quad_cortex(&explicit_uid) == 0);
    char long_name[180];
    memset(long_name, 'X', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = '\0';
    names[1] = long_name;
    CHECK(find_quad_cortex(&implicit) == 1);
    CHECK(find_quad_cortex(&explicit_uid) == 0);
    names[1] = "Custom QC";
    offline[1] = 1;
    CHECK(find_quad_cortex(&explicit_uid) == 0);
    offline[1] = 0;
    names[1] = "Quad Cortex";
    CHECK(find_quad_cortex(&implicit) == 0);
    CHECK(find_quad_cortex(&explicit_uid) == 2);
    CHECK(qc_recall(qc_slot_index("7H"), -1, false, 0, 222, error, sizeof(error)) == 0);
    CHECK(sent == 1 && last_destination == 2);
    sent = 0;
    endpoint_count = 1;
    names[0] = "IAC Driver Bus 1";
    uids[0] = 54321;
    CHECK(qc_recall(qc_slot_index("7H"), -1, false, 0, 54321, error, sizeof(error)) != 0);
    CHECK(sent == 0);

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
