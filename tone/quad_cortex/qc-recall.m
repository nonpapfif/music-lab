#include "qc-midi.h"
#include <Foundation/Foundation.h>
#include <errno.h>
#include <limits.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

static int lock_cortex(void) {
    @autoreleasepool {
        NSURL *directory = NSFileManager.defaultManager.temporaryDirectory;
        NSURL *lock_url = [directory URLByAppendingPathComponent:@"music-lab-cortex-driver.lock"];
        int descriptor = open(lock_url.fileSystemRepresentation,
                              O_CREAT | O_RDWR | O_NOFOLLOW, S_IRUSR | S_IWUSR);
        if (descriptor < 0) {
            perror("Could not open the Cortex Control lock");
            return -1;
        }
        if (flock(descriptor, LOCK_EX | LOCK_NB) != 0) {
            if (errno == EWOULDBLOCK) {
                fprintf(stderr, "Another Music Lab operation is using Quad Cortex.\n");
            } else {
                perror("Could not acquire the Cortex Control lock");
            }
            close(descriptor);
            return -1;
        }
        return descriptor;
    }
}

static int print_events(const MIDIEventList *events, void *context) {
    const MIDIEventPacket *packet = events->packet;
    const UInt32 *words = packet->words;
    printf("slot=%s msb=%u lsb=%u program=%u scene=%d\n", (const char *)context,
           words[0] & 0x7f, words[1] & 0x7f, (words[2] >> 8) & 0x7f,
           packet->wordCount == 4 ? (int)(words[3] & 0x7f) : -1);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Usage: qc-recall SLOT --bank-scheme standard-8 "
             "[--scene A-H] [--allow-reference 7A] [--allow-bank N] [--midi-uid UID] [--validate]");
        return 0;
    }
    int index = argc >= 2 ? qc_slot_index(argv[1]) : -1;
    int scene = -1;
    bool allow_reference = false, validate = false, standard_bank = false;
    uint32_t allowed_banks = 0;
    MIDIUniqueID midi_uid = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--scene") == 0 && i + 1 < argc && scene == -1 &&
            strlen(argv[i + 1]) == 1 && argv[i + 1][0] >= 'A' && argv[i + 1][0] <= 'H') {
            scene = argv[++i][0] - 'A';
        } else if (strcmp(argv[i], "--bank-scheme") == 0 && i + 1 < argc &&
                   !standard_bank && strcmp(argv[i + 1], "standard-8") == 0) {
            standard_bank = true;
            ++i;
        } else if (strcmp(argv[i], "--allow-reference") == 0 && i + 1 < argc &&
                   !allow_reference && strcmp(argv[i + 1], "7A") == 0) {
            allow_reference = true;
            ++i;
        } else if (strcmp(argv[i], "--allow-bank") == 0 && i + 1 < argc &&
                   strlen(argv[i + 1]) == 1 && argv[i + 1][0] >= '1' &&
                   argv[i + 1][0] <= '6' &&
                   !(allowed_banks & (1u << (argv[i + 1][0] - '1')))) {
            allowed_banks |= 1u << (argv[++i][0] - '1');
        } else if (strcmp(argv[i], "--midi-uid") == 0 && i + 1 < argc && midi_uid == 0) {
            char *end = NULL;
            const char *value = argv[++i];
            errno = 0;
            long uid = strtol(value, &end, 10);
            char canonical[32];
            snprintf(canonical, sizeof(canonical), "%ld", uid);
            if (errno || *end || uid == 0 || uid < INT32_MIN || uid > INT32_MAX ||
                strcmp(value, canonical) != 0) {
                fprintf(stderr, "Invalid MIDI UID.\n");
                return 2;
            }
            midi_uid = (MIDIUniqueID)uid;
        } else if (strcmp(argv[i], "--validate") == 0 && !validate) {
            validate = true;
        } else {
            fprintf(stderr, "Invalid arguments. See --help.\n");
            return 2;
        }
    }
    if (!standard_bank || !qc_slot_allowed(index, allow_reference, allowed_banks)) {
        fprintf(stderr, "Specify a valid slot and --bank-scheme standard-8; "
                        "4A and 7A require --allow-reference 7A; banks 1-6 require --allow-bank N.\n");
        return 2;
    }
    if (validate) {
        return qc_dispatch_recall(index, scene, allow_reference, allowed_banks, print_events, argv[1]);
    }
    int descriptor = lock_cortex();
    if (descriptor < 0) return 1;
    int status = qc_recall(index, scene, allow_reference, allowed_banks, midi_uid, NULL, 0);
    close(descriptor);
    return status;
}
