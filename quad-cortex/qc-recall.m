#include <CoreMIDI/CoreMIDI.h>
#include <Foundation/Foundation.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

static int lock_cortex(void) {
    @autoreleasepool {
        NSURL *directory = NSFileManager.defaultManager.temporaryDirectory;
        NSURL *lock_url = [directory URLByAppendingPathComponent:@"tonedesk-cortex-driver.lock"];
        int descriptor = open(lock_url.fileSystemRepresentation,
                              O_CREAT | O_RDWR | O_NOFOLLOW, S_IRUSR | S_IWUSR);
        if (descriptor < 0) {
            perror("Could not open the Cortex Control lock");
            return -1;
        }
        if (flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
            if (errno == EWOULDBLOCK) {
                fprintf(stderr, "Another ToneDesk operation is using Quad Cortex.\n");
            } else {
                perror("Could not acquire the Cortex Control lock");
            }
            close(descriptor);
            return -1;
        }
        return descriptor;
    }
}

static MIDIEndpointRef find_quad_cortex(void) {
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

static int recall_slot(char slot) {
    MIDIEndpointRef destination = find_quad_cortex();
    if (!destination) {
        fprintf(stderr, "Connect one Quad Cortex USB MIDI destination.\n");
        return 1;
    }

    MIDIClientRef client = 0;
    MIDIPortRef port = 0;
    OSStatus status = MIDIClientCreate(CFSTR("ToneDesk"), NULL, NULL, &client);
    if (status == noErr) {
        status = MIDIOutputPortCreate(client, CFSTR("Preset recall"), &port);
    }
    if (status == noErr) {
        // My Presets, first group of 128, eight slots per displayed bank.
        UInt8 program = 8 + (UInt8)(slot - 'A');
        const UInt32 words[] = {
            MIDI1UPControlChange(0, 0, 0, 0),
            MIDI1UPControlChange(0, 0, 32, 1),
            MIDI1UPProgramChange(0, 0, program)
        };
        MIDIEventList events;
        MIDIEventPacket *packet = MIDIEventListInit(&events, kMIDIProtocol_1_0);
        if (!MIDIEventListAdd(&events, sizeof(events), packet, 0, 3, words)) {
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

int main(int argc, char **argv) {
    if (argc != 2 || strlen(argv[1]) != 2 || argv[1][0] != '2' ||
        strchr("FGH", argv[1][1]) == NULL) {
        fprintf(stderr, "Choose a saved KICK BACK slot: 2F, 2G or 2H.\n");
        return 2;
    }
    int descriptor = lock_cortex();
    if (descriptor < 0) return 1;
    int status = recall_slot(argv[1][1]);
    close(descriptor);
    return status;
}
