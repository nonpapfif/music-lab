"""Offline tests for the Gemini command and its one-submission receipt."""

import base64
import errno
import hashlib
import io
import json
import runpy
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http import client
from pathlib import Path
from threading import Barrier
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError
from urllib.request import OpenerDirector, urlopen

from tools import song_analysis

KEY = "AIzaFakeTestKey_12345678901234567890"
RECORD = "test-artist-song/studio"
SOURCE = "Test recording"
MODEL = "gemini-fake"
OPEN = OpenerDirector.open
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
        self.enterContext(
            patch.object(OpenerDirector, "open", side_effect=self.urlopen)
        )
        self.enterContext(
            patch(
                "socket.create_connection", side_effect=AssertionError("Network access")
            )
        )

    @contextmanager
    def fake_hosts(self, replies: Mapping[str, bytes | Exception]) -> Iterator[Mock]:
        connections = Mock()

        class FakeHTTPSConnection(client.HTTPConnection):
            def __init__(self, host: str, *, timeout: float, **kwargs: object) -> None:
                super().__init__(host, timeout=timeout)
                sock = Mock()
                connections(host, sock)
                reply = replies[host]
                if isinstance(reply, bytes):
                    sock.makefile.return_value = io.BytesIO(reply)
                else:
                    sock.makefile.side_effect = reply
                self.sock = sock

        with (
            patch("urllib.request.urlopen", urlopen),
            patch("urllib.request._opener", None),
            patch.object(OpenerDirector, "open", OPEN),
            patch("urllib.request.getproxies", return_value={}),
            patch("http.client.HTTPSConnection", FakeHTTPSConnection),
        ):
            yield connections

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
        self.assertEqual(
            req.full_url,
            f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        )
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

    def test_wrapped_dns_failure_clears_pending_receipt(self) -> None:
        self.urlopen.side_effect = URLError(socket.gaierror(socket.EAI_NONAME, KEY))
        code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertIn("gaierror", err)
        self.assertNotIn(KEY, err)
        self.assertFalse(self.receipt.exists())
        self.urlopen.side_effect = lambda *args, **kwargs: io.BytesIO(RESPONSE.encode())
        self.assertEqual(self.cli(*self.options)[0], 0)

    def assert_pending(self) -> None:
        self.assertTrue(self.receipt.is_file())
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
            ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"),
            URLError(
                ConnectionRefusedError(errno.ECONNREFUSED, "Proxy connection refused")
            ),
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

    def test_errors_reading_status_after_post_keep_pending_receipt(self) -> None:
        host = "generativelanguage.googleapis.com"
        for error in (
            ConnectionRefusedError(errno.ECONNREFUSED, KEY),
            socket.gaierror(socket.EAI_NONAME, KEY),
        ):
            with self.subTest(error=type(error).__name__):
                self.receipt.unlink(missing_ok=True)
                with self.fake_hosts({host: error}) as connections:
                    code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                sock = connections.call_args.args[1]
                writes = b"".join(call.args[0] for call in sock.sendall.call_args_list)
                self.assertIn(b"POST ", writes)
                self.assertIn(b'"inlineData"', writes)
                self.assert_pending()
                self.assertIn(type(error).__name__, err)
                self.assertNotIn(KEY, err)

    def test_transport_diagnostics_never_emit_exception_text(self) -> None:
        injected = repr(KEY + "\n")

        class IncompleteReadWithPayload(client.IncompleteRead):
            def __str__(self) -> str:
                return injected

        for error in (
            ssl.SSLError(injected),
            URLError(ssl.SSLError(injected)),
            client.BadStatusLine(injected),
            IncompleteReadWithPayload(KEY.encode()),
        ):
            for stage in ("open", "read"):
                with self.subTest(error=type(error).__name__, stage=stage):
                    self.receipt.unlink(missing_ok=True)
                    if stage == "open":
                        self.urlopen.side_effect = error
                    else:
                        response = MagicMock()
                        response.__enter__.return_value = response
                        response.read.side_effect = error
                        self.urlopen.side_effect = None
                        self.urlopen.return_value = response
                    code, out, err = self.cli(*self.options)
                    self.assertEqual((code, out), (1, ""))
                    self.assertNotIn(KEY, err)
                    self.assertNotIn("Traceback", err)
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

    def test_redirect_does_not_contact_second_host(self) -> None:
        host = "generativelanguage.googleapis.com"
        replies = {
            host: b"HTTP/1.1 302 Found\r\nLocation: https://second.invalid/\r\n"
            b"Content-Length: 0\r\n\r\n",
            "second.invalid": b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
        }
        with self.fake_hosts(replies) as connections:
            code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertEqual([call.args[0] for call in connections.call_args_list], [host])
        self.assertIn("HTTP Error 302", err)
        self.assert_pending()

    def test_http_status_policy_and_safe_error_status(self) -> None:
        clear = (400, 401, 402, 403, 404, 413, 429)
        for status in (*clear, 408, 409, 422, 500, 503):
            with self.subTest(status=status):
                self.receipt.unlink(missing_ok=True)
                escaped_key = f"\\u{ord(KEY[0]):04x}{KEY[1:]}"
                prefix = '{"error":{"status":"RESOURCE_EXHAUSTED", "message":"'
                body = prefix.ljust(235, "A") + escaped_key + '"}}'
                self.urlopen.side_effect = HTTPError(
                    "https://example.invalid",
                    status,
                    f"Request error {KEY!r}",
                    client.HTTPMessage(),
                    io.BytesIO(body.encode()),
                )
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"HTTP Error {status}", err)
                self.assertIn("RESOURCE_EXHAUSTED", err)
                self.assertNotIn(KEY, err)
                self.assertNotIn(escaped_key[:5], err)
                self.assertNotIn("Request error", err)
                if status in clear:
                    self.assertFalse(self.receipt.exists())
                else:
                    self.assert_pending()

    def test_http_error_status_cannot_echo_key_or_an_invalid_value(self) -> None:
        for status in (KEY, "UNAVAIL", "UPPER -- unsafe", 42):
            with self.subTest(status=status):
                self.receipt.unlink(missing_ok=True)
                self.urlopen.side_effect = HTTPError(
                    "https://example.invalid",
                    503,
                    KEY,
                    client.HTTPMessage(),
                    io.BytesIO(json.dumps({"error": {"status": status}}).encode()),
                )
                self.assertEqual(self.cli(*self.options), (1, "", "HTTP Error 503\n"))
                self.assert_pending()

    def test_incomplete_http_error_body_keeps_pending_receipt(self) -> None:
        host = "generativelanguage.googleapis.com"
        payload = b"x" * 4096
        for framing in (
            b"Content-Length: 4097\r\n\r\n" + payload,
            b"Transfer-Encoding: chunked\r\n\r\n1000\r\n" + payload + b"\r\n",
        ):
            with self.subTest(framing=framing.splitlines()[0]):
                self.receipt.unlink(missing_ok=True)
                reply = b"HTTP/1.1 400 Secret-" + KEY.encode() + b"\r\n" + framing
                with self.fake_hosts({host: reply}):
                    code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("HTTP Error 400", err)
                self.assert_pending()
                self.assertIn("IncompleteRead", err)
                self.assertNotIn(KEY, err)

    def test_unexpected_success_body_stays_pending(self) -> None:
        for body in (b"not JSON", b"[1,2]", b"null", b"\xff"):
            with self.subTest(body=body):
                self.receipt.unlink(missing_ok=True)
                self.urlopen.side_effect = None
                self.urlopen.return_value = io.BytesIO(body)
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("Unexpected Gemini response", err)
                self.assertIn(str(self.receipt), err)
                self.assertIn("Inspect", err)
                self.assertNotIn("Traceback", err)
                saved = self.receipt.read_bytes()
                metadata = json.loads(saved)
                self.assertNotIn("raw", metadata)
                self.assertEqual(base64.b64decode(metadata["raw_base64"]), body)
                calls = self.urlopen.call_count
                code, out, err = self.cli()
                self.assertEqual((code, out), (1, ""))
                self.assertIn("Prior submission requires inspection", err)
                self.assertEqual(self.urlopen.call_count, calls)
                self.assertEqual(self.receipt.read_bytes(), saved)
                self.assertFalse(self.dest.exists())

    def test_unexpected_legacy_raw_response_stays_unchanged(self) -> None:
        self.receipt.parent.mkdir(parents=True)
        for raw in ("not JSON", "[1,2]", "null"):
            with self.subTest(raw=raw):
                self.receipt.write_text(
                    json.dumps(
                        {
                            "source": SOURCE,
                            "model": MODEL,
                            "audio": str(self.audio.resolve()),
                            "sha256": hashlib.sha256(
                                self.audio.read_bytes()
                            ).hexdigest(),
                            "raw": raw,
                        },
                        indent=3,
                    )
                )
                saved = self.receipt.read_bytes()
                with patch.object(song_analysis.os, "environ", {}):
                    for options in (self.options, []):
                        code, out, err = self.cli(*options)
                        self.assertEqual((code, out), (1, ""))
                        self.assertIn("Unexpected Gemini response", err)
                        self.assertIn(str(self.receipt), err)
                        self.assertIn("Inspect", err)
                        self.assertNotIn("Traceback", err)
                        self.assertEqual(self.receipt.read_bytes(), saved)
                        self.assertFalse(self.dest.exists())
                self.urlopen.assert_not_called()

    def test_invalid_header_key_prevents_receipt_and_request(self) -> None:
        for key in (KEY + "\n", KEY + "\r"):
            with self.subTest(key=repr(key)), patch.object(
                song_analysis.os, "environ", {"GEMINI_API_KEY": key}
            ):
                self.receipt.unlink(missing_ok=True)
                self.dest.unlink(missing_ok=True)
                self.urlopen.reset_mock()
                code, out, err = self.cli(*self.options)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("GEMINI_API_KEY", err)
                self.assertNotIn(KEY, err)
                self.assertFalse(self.receipt.exists())
                self.urlopen.assert_not_called()

    def test_unexpected_body_save_failure_stays_pending(self) -> None:
        self.urlopen.side_effect = None
        self.urlopen.return_value = io.BytesIO(b"not JSON")
        with patch.object(song_analysis.os, "replace", side_effect=OSError("disk full")):
            code, out, err = self.cli(*self.options)
        self.assertEqual((code, out), (1, ""))
        self.assertIn(str(self.receipt), err)
        self.assertIn("could not save", err)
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

    def test_incomplete_response_omits_invalid_enum_on_request_and_replay(self) -> None:
        for value in (
            KEY,
            repr(KEY),
            "X" * 65,
            "9_BAD",
            "X_\nREST",
            42,
            {"token": KEY},
        ):
            for field in ("finishReason", "blockReason"):
                with self.subTest(field=field, value=value):
                    self.receipt.unlink(missing_ok=True)
                    data = (
                        {"candidates": [{field: value}]}
                        if field == "finishReason"
                        else {"promptFeedback": {field: value}}
                    )
                    raw = json.dumps(data)
                    self.urlopen.side_effect = None
                    self.urlopen.return_value = io.BytesIO(raw.encode())
                    code, out, err = self.cli(*self.options)
                    self.assertEqual((code, out), (1, ""))
                    self.assertNotIn(KEY, err)
                    self.assertIn("Response incomplete. Inspect", err)
                    self.assertEqual(json.loads(self.receipt.read_text())["raw"], raw)
                    calls = self.urlopen.call_count
                    with patch.object(song_analysis.os, "environ", {}):
                        self.assertEqual(self.cli(), (code, out, err))
                    self.assertEqual(self.urlopen.call_count, calls)


if __name__ == "__main__":
    unittest.main()
