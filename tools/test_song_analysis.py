"""Offline tests for the Gemini command and its one-submission receipt."""

import errno
import hashlib
import io
import json
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from http import client
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request

from tools import song_analysis

KEY = "fake-test-api-key"
RECORD = "test-artist-song/studio"
SOURCE = "Test recording"
MODEL = "gemini-fake"
RESPONSE = (
    json.dumps(
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": "An audible layer."}]},
                    "finishReason": "STOP",
                }
            ],
            "modelVersion": MODEL,
        }
    )
    + "\n"
)


class SongAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subprocess.run(["git", "init", "--quiet"], cwd=self.root, check=True)
        self.script = self.root / "tools" / "song_analysis.py"
        self.script.parent.mkdir()
        shutil.copyfile(song_analysis.__file__, self.script)
        self.audio = self.root / "test.flac"
        self.audio.write_bytes(b"generated audio bytes")
        self.dest = self.root / "analysis" / f"{RECORD}.md"
        self.receipt = self.root / ".git" / "song-analysis" / f"{RECORD}.json"
        self.options = [
            "--source",
            SOURCE,
            "--model",
            MODEL,
            "--audio",
            str(self.audio),
        ]
        self.enterContext(
            patch.object(song_analysis.os, "environ", {"GEMINI_API_KEY": KEY})
        )
        self.enterContext(
            patch.object(Path, "home", side_effect=AssertionError("Key file access"))
        )
        self.urlopen: Mock = self.enterContext(patch("urllib.request.urlopen"))
        self.urlopen.side_effect = lambda *args, **kwargs: io.BytesIO(RESPONSE.encode())

    def cli(self, *options: str) -> tuple[int, str, str]:
        argv = [str(self.script), RECORD, "--analyze-new", *options]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()) as out,
            redirect_stderr(io.StringIO()) as err,
            self.assertRaises(SystemExit) as result,
        ):
            runpy.run_path(str(self.script), run_name="__main__")
        code = result.exception.code
        if isinstance(code, str):
            return 1, out.getvalue(), err.getvalue() + code + "\n"
        return code or 0, out.getvalue(), err.getvalue()

    def test_success_and_saved_response_do_not_resubmit(self) -> None:
        code, report, err = self.cli(*self.options)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("An audible layer.", report)
        self.assertEqual(self.dest.read_text(), report)
        self.assertEqual(json.loads(self.receipt.read_text())["raw"], RESPONSE)
        saved = self.receipt.read_bytes()
        self.assertEqual(self.cli(*self.options), (0, report, ""))
        self.dest.unlink()
        self.assertEqual(self.cli(), (0, report, ""))
        self.assertEqual(self.receipt.read_bytes(), saved)
        self.urlopen.assert_called_once()
        req = self.urlopen.call_args.args[0]
        self.assertEqual(req.get_header("X-goog-api-key"), KEY)
        self.assertEqual(self.urlopen.call_args.kwargs, {"timeout": 300})

    def test_saved_response_rejects_mismatched_source_model_and_audio(self) -> None:
        self.assertEqual(self.cli(*self.options)[0], 0)
        self.dest.unlink()
        self.audio.write_bytes(b"other data at the same path")
        for options, message in [
            (["--source", "Different recording"], "Saved source differs"),
            (["--model", "gemini-other"], "Saved model differs"),
            (["--audio", str(self.audio)], "Saved audio hash differs"),
            (
                ["--audio", str(self.root / "unknown.flac")],
                "Cannot match the supplied audio path",
            ),
        ]:
            with self.subTest(options=options):
                code, out, err = self.cli(*options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(message, err)
                self.assertFalse(self.dest.exists())
        self.urlopen.assert_called_once()

    def test_exclusive_receipt_prevents_two_simultaneous_submissions(self) -> None:
        from argparse import Namespace

        args = Namespace(record=RECORD, source=SOURCE, model=MODEL, audio=self.audio)
        before_publish = Barrier(2)
        atomic_write = song_analysis.atomic_write

        def concurrent_write(path: Path, data: str, *, exclusive: bool = False) -> None:
            if exclusive:
                before_publish.wait(timeout=5)
            atomic_write(path, data, exclusive=exclusive)

        with (
            patch.object(song_analysis, "urlopen", self.urlopen),
            patch.object(song_analysis, "atomic_write", concurrent_write),
            ThreadPoolExecutor(2) as pool,
        ):
            runs = [
                pool.submit(song_analysis.analyze, args, self.receipt) for _ in range(2)
            ]
            outcomes = [run.exception(timeout=10) for run in runs]
        self.assertEqual(sum(isinstance(item, FileExistsError) for item in outcomes), 1)
        self.assertEqual(outcomes.count(None), 1)
        self.assertEqual(json.loads(self.receipt.read_text())["raw"], RESPONSE)
        self.urlopen.assert_called_once()

    def test_size_limit_is_checked_before_creating_a_receipt(self) -> None:
        with self.audio.open("wb") as stream:
            stream.truncate(14_000_001)
        code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("under 14 MB", err)
        self.assertFalse(self.receipt.exists())
        self.urlopen.assert_not_called()

    def test_dns_and_refused_connections_clear_pending_receipt(self) -> None:
        no_dns = socket.gaierror(socket.EAI_NONAME, "Name not known")
        refused = ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")

        def refused_proxy(request: Request, **kwargs: object) -> None:
            request.set_proxy("proxy.invalid:443", "https")
            raise URLError(refused)

        for error in (
            no_dns,
            URLError(no_dns),
            refused,
            URLError(refused),
            refused_proxy,
        ):
            with self.subTest(error=error):
                self.receipt.unlink(missing_ok=True)
                self.urlopen.side_effect = error
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertTrue(err)
                self.assertFalse(self.receipt.exists())
        self.urlopen.side_effect = lambda *args, **kwargs: io.BytesIO(RESPONSE.encode())
        self.assertEqual(self.cli(*self.options)[0], 0)

    def assert_pending(self) -> None:
        saved = self.receipt.read_bytes()
        self.assertEqual(
            json.loads(saved),
            {
                "source": SOURCE,
                "model": MODEL,
                "audio": str(self.audio.resolve()),
                "sha256": hashlib.sha256(self.audio.read_bytes()).hexdigest(),
            },
        )
        calls = self.urlopen.call_count
        code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("Prior submission requires inspection", err)
        self.assertEqual(self.urlopen.call_count, calls)
        self.assertEqual(self.receipt.read_bytes(), saved)
        self.assertFalse(self.dest.exists())

    def test_uncertain_transport_failures_keep_pending_receipt(self) -> None:
        for error in (
            TimeoutError("Timed out"),
            URLError(TimeoutError("Timed out")),
            URLError(ConnectionResetError(errno.ECONNRESET, "Connection reset")),
            URLError("Connection refused"),
            client.RemoteDisconnected("Peer disconnected"),
            client.BadStatusLine("Invalid status"),
        ):
            with self.subTest(error=error):
                self.receipt.unlink(missing_ok=True)
                self.urlopen.side_effect = error
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertTrue(err)
                self.assert_pending()

    def test_incomplete_read_is_reported_and_keeps_pending_receipt(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = client.IncompleteRead(b"partial", 100)
        self.urlopen.side_effect = None
        self.urlopen.return_value = response
        code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("IncompleteRead", err)
        self.assert_pending()

    def test_dns_failure_during_response_read_keeps_pending_receipt(self) -> None:
        class BrokenResponse(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                raise socket.gaierror(socket.EAI_NONAME, "Response error")

        self.urlopen.side_effect = lambda *args, **kwargs: BrokenResponse()
        self.assertEqual(self.cli(*self.options)[0], 1)
        self.assert_pending()

    def test_failures_after_a_redirect_keep_pending_receipt(self) -> None:
        handler = HTTPRedirectHandler()
        opener = Mock()
        handler.add_parent(opener)

        def redirected(request: Request, *, timeout: int) -> None:
            headers = client.HTTPMessage()
            headers["Location"] = "https://second.invalid"
            request.timeout = timeout
            handler.http_error_302(request, io.BytesIO(), 302, "Redirect", headers)

        self.urlopen.side_effect = redirected
        for error in (
            URLError(ConnectionRefusedError(errno.ECONNREFUSED, "Redirect refused")),
            HTTPError(
                "https://second.invalid",
                404,
                "Redirect target not found",
                client.HTTPMessage(),
                io.BytesIO(),
            ),
        ):
            with self.subTest(error=error):
                self.receipt.unlink(missing_ok=True)
                opener.open.side_effect = error
                self.assertEqual(self.cli(*self.options)[0], 1)
                self.assert_pending()

    def test_http_status_policy_and_sanitized_error_excerpt(self) -> None:
        clear = (400, 401, 402, 403, 404, 413, 429)
        for status in (*clear, 408, 409, 422, 500, 503):
            with self.subTest(status=status):
                self.receipt.unlink(missing_ok=True)
                body = f"Provider detail for {KEY}. " + "Z" * 500
                self.urlopen.side_effect = HTTPError(
                    "https://example.invalid",
                    status,
                    f"Request error {KEY}",
                    client.HTTPMessage(),
                    io.BytesIO(body.encode()),
                )
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"HTTP Error {status}", err)
                self.assertIn("Provider detail", err)
                self.assertNotIn(KEY, err)
                self.assertNotIn("Z" * 500, err)
                if status in clear:
                    self.assertFalse(self.receipt.exists())
                else:
                    self.assert_pending()

    def test_incomplete_http_error_body_keeps_pending_receipt(self) -> None:
        class BrokenBody(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                raise client.IncompleteRead(b"partial")

        sock = Mock()
        sock.makefile.return_value = io.BytesIO(
            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 20\r\n\r\npartial"
        )
        response = client.HTTPResponse(sock)
        response.begin()
        for body in (BrokenBody(), response):
            with self.subTest(body=type(body).__name__):
                self.receipt.unlink(missing_ok=True)
                self.urlopen.side_effect = HTTPError(
                    "https://example.invalid",
                    400,
                    f"Request error {KEY}",
                    client.HTTPMessage(),
                    body,
                )
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("HTTP Error 400", err)
                self.assertIn("IncompleteRead", err)
                self.assertNotIn(KEY, err)
                self.assert_pending()

    def test_incomplete_response_preserves_raw_and_reports_reason_on_replay(
        self,
    ) -> None:
        self.urlopen.side_effect = None
        for response, reason in (
            (
                {"candidates": [{"content": None, "finishReason": "MAX_TOKENS"}]},
                "MAX_TOKENS",
            ),
            ({"promptFeedback": {"blockReason": "SAFETY"}}, "SAFETY"),
            ({"candidates": [{"finishReason": "STOP"}]}, "STOP"),
        ):
            with self.subTest(reason=reason):
                self.receipt.unlink(missing_ok=True)
                raw = json.dumps(response, indent=3)
                self.urlopen.return_value = io.BytesIO(raw.encode())
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(reason, err)
                self.assertIn(str(self.receipt), err)
                saved = self.receipt.read_bytes()
                self.assertEqual(json.loads(saved)["raw"], raw)
                calls = self.urlopen.call_count
                self.assertEqual(self.cli(), (code, out, err))
                self.assertEqual(self.urlopen.call_count, calls)
                self.assertEqual(self.receipt.read_bytes(), saved)
                self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
