"""Load the shared separation code under the existing Music Copy module names."""

import os
from importlib.util import find_spec

from musiccopy.runtime import ROOT


def _engine_paths() -> list[str]:
    sibling = ROOT.parent / "projects/stem-analysis/stem_separation"
    if (sibling / "__init__.py").is_file():
        return [str(sibling)]

    spec = find_spec("stem_separation")
    if spec and spec.submodule_search_locations:
        return list(spec.submodule_search_locations)

    # Dedicated interpreters only share the separation package from Studio.
    studio = ROOT / os.environ.get("UV_PROJECT_ENVIRONMENT", ".venv")
    for package in sorted(studio.glob("lib/python*/site-packages/stem_separation")):
        if (package / "__init__.py").is_file():
            return [str(package)]
    raise ModuleNotFoundError(
        "Install the stem-analysis dependency or sync the Rearrange Studio environment",
        name="stem_separation",
    )


__path__ = _engine_paths()
