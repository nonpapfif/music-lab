#include "qc-midi.h"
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

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Usage: qc-recall SLOT [--scene A-H] [--allow-reference 7A] [--validate]");
        return 0;
    }
    int index = argc >= 2 ? qc_slot_index(argv[1]) : -1;
    int scene = -1;
    bool allow_reference = false, validate = false;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--scene") == 0 && i + 1 < argc && scene == -1 &&
            strlen(argv[i + 1]) == 1 && argv[i + 1][0] >= 'A' && argv[i + 1][0] <= 'H') {
            scene = argv[++i][0] - 'A';
        } else if (strcmp(argv[i], "--allow-reference") == 0 && i + 1 < argc &&
                   !allow_reference && strcmp(argv[i + 1], "7A") == 0) {
            allow_reference = true;
            ++i;
        } else if (strcmp(argv[i], "--validate") == 0 && !validate) {
            validate = true;
        } else {
            fprintf(stderr, "Invalid arguments. See --help.\n");
            return 2;
        }
    }
    if (index < 0 || (index == 48 && !allow_reference)) {
        fprintf(stderr, "Specify a valid slot; 7A requires --allow-reference 7A.\n");
        return 2;
    }
    if (validate) {
        printf("slot=%s msb=%d lsb=1 program=%d scene=%d\n",
               argv[1], index / 128, index % 128, scene);
        return 0;
    }
    int descriptor = lock_cortex();
    if (descriptor < 0) return 1;
    int status = qc_recall(index, scene, allow_reference);
    close(descriptor);
    return status;
}
