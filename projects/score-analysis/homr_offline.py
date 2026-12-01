"""Launch the verified homr interface with model downloads disabled."""

from importlib.metadata import version
from typing import NoReturn
from unittest.mock import patch

HOMR_VERSION = "0.7.0"


def offline_download(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("A required homr or OCR model is missing locally")


def main() -> None:
    if version("homr") != HOMR_VERSION:
        raise RuntimeError(f"Expected homr {HOMR_VERSION}")

    from homr.main import main as recognize

    with (
        patch("homr.download_utils.download_file", offline_download),
        patch(
            "rapidocr.utils.download_file.DownloadFile._make_http_request",
            offline_download,
        ),
    ):
        recognize()


if __name__ == "__main__":
    main()
