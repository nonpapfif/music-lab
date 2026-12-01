"""Hash a local artifact without loading it into memory."""

from stem_separation.runtime import file_sha256

__all__ = ["file_sha256"]
