"""Create an isolated Git history for native supervisor tests."""

import subprocess
from pathlib import Path


class GitFixture:
    def __init__(self, checkout: Path) -> None:
        self.checkout = checkout
        self.git("init", "-q")
        self.commit()

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=self.checkout, text=True).strip()

    def commit(self) -> None:
        self.git("add", ".")
        self.git(
            "-c",
            "user.name=Offline Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "Test revision",
        )
