"""Verify delivered VST3 files with the host file loader and play an unseen phrase."""

from pathlib import Path

from minifreak_lab.release_verification import transfer

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    transfer(ROOT)


if __name__ == "__main__":
    main()
