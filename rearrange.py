"""Arrange a source passage for a lineup and export a rehearsal package."""

from arrangement.engine import arrange, midi, parts, score_xml
from rearrange_studio.arrange_cli import main

__all__ = ["arrange", "main", "midi", "parts", "score_xml"]


if __name__ == "__main__":
    main()
