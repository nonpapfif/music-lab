import site
import subprocess
import venv
from pathlib import Path

import pytest


@pytest.fixture
def child_runtime(tmp_path: Path) -> tuple[Path, Path]:
    """Use locked dependencies and keep child hooks in their own virtual environment."""
    folder = tmp_path / "runtime"
    venv.create(folder, symlinks=True)
    python = folder / "bin/python"
    packages = Path(
        subprocess.check_output(
            [python, "-I", "-B", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    (packages / "test-dependencies.pth").write_text(
        f"import sys; sys.pycache_prefix = {str(tmp_path / 'pycache')!r}\n"
        + "\n".join(site.getsitepackages())
        + "\n"
    )
    return python, packages
