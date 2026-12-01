"""Compatibility entry point for the Music Copy workflow."""

import sys

from musiccopy import workflow

if __name__ == "__main__":
    workflow.main()
else:
    sys.modules[__name__] = workflow
