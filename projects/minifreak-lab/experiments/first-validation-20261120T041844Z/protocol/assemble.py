"""Concatenate level-matched anonymous takes in their existing playback order."""

from pathlib import Path

from minifreak_lab.release_verification import assemble

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    assemble(ROOT)


if __name__ == "__main__":
    main()
