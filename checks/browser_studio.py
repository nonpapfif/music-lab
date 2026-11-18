"""Exercise the visible studio in a real browser using an isolated session library."""

import argparse
import socket
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from playwright.sync_api import expect, sync_playwright

from studio_server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", help="Installed browser channel, e.g. chrome")
    args = parser.parse_args()
    with TemporaryDirectory() as temp, socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        port = endpoint.getsockname()[1]
        app = create_app(Path(temp))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        host = threading.Thread(target=server.run, kwargs={"sockets": [endpoint]})
        host.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel=args.channel)
                page = browser.new_page(viewport={"width": 1280, "height": 850})
                failures: list[str] = []
                page.on("pageerror", lambda error: failures.append(str(error)))
                page.goto(f"http://127.0.0.1:{port}")
                page.get_by_role("button", name="Open demo session").click()
                expect(page.locator("#render")).to_be_enabled(timeout=30000)
                page.locator("#preset").select_option("two-guitars")
                page.get_by_role("button", name="Source review").click()
                page.locator("#filter").select_option("uncertain")
                page.locator(".phrase summary").first.click()
                page.get_by_label("Notes by step", exact=False).fill("60 - - -")
                page.reload()
                expect(page.locator("#render")).to_be_enabled(timeout=15000)
                expect(page.locator("#preset")).to_have_value("two-guitars")
                page.locator("#render").click()
                expect(page.get_by_role("link", name="score.pdf", exact=True)).to_be_visible(
                    timeout=60000
                )
                with page.expect_download() as result:
                    page.get_by_role("link", name="score.pdf", exact=True).click()
                assert result.value.suggested_filename == "score.pdf"
                page.set_viewport_size({"width": 390, "height": 820})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.get_by_role("button", name="Lineup", exact=True).click()
                page.locator("#preset").select_option("two-keys")
                page.locator("#render").click()
                expect(page.locator(".variant")).to_have_count(2, timeout=60000)
                demo_key = page.locator("#history").input_value()
                reference = app.state.sessions.repo.artifact(demo_key, "Reference")
                page.locator("#mix").set_input_files(str(reference))
                page.get_by_text("Analysis settings & stems", exact=True).click()
                page.locator("select[name=backend]").select_option("dsp")
                page.locator("input[name=first_downbeat]").fill("0.125")
                page.locator("input[name=bpm]").fill("104")
                page.locator("#analyze").click()
                expect(page.locator("#history")).not_to_have_value(demo_key, timeout=15000)
                page.get_by_role("button", name="Source review").click()
                expect(page.locator("#source-summary")).to_contain_text("0.125 s", timeout=30000)
                page.locator("#filter").select_option("all")
                page.locator(".phrase summary").first.click()
                page.locator(".phrase").first.get_by_role(
                    "button", name="Listen", exact=False
                ).click()
                page.wait_for_function("document.getElementById('player').currentTime > 0.125")
                page.locator("input[name=first_downbeat]").fill("0.25")
                page.locator("#reanalyze").click()
                expect(page.locator("#source-summary")).to_contain_text("0.250 s", timeout=30000)
                assert not failures, failures
                browser.close()
        finally:
            server.should_exit = True
            host.join(timeout=30)


if __name__ == "__main__":
    main()
