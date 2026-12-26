"""Run the public Studio end to end with real local uploads, downloads and HTTP workers."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(os.environ.get("STUDIO_ROOT") or Path(__file__).resolve().parents[1]).resolve()
STUDIO_PYTHON = os.environ.get("STUDIO_PYTHON", sys.executable)


@contextmanager
def running_studio():
    with subprocess.Popen(
        [STUDIO_PYTHON, "studio.py", "--no-browser"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
    ) as process:
        try:
            url = process.stdout.readline().strip()
            assert url.startswith("http://127.0.0.1:")
            yield url
        finally:
            process.terminate()
            process.wait(timeout=15)


def live_ui(page, url, directory):
    page.goto(url)
    expect(page.locator("#start")).to_be_enabled()
    page.on("dialog", lambda d: d.accept())
    for width in (375, 1320):
        page.set_viewport_size({"width": width, "height": 890})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.click("#lang")
    page.click("#start")
    expect(page.locator("#deploy")).to_be_visible(timeout=30000)
    for key in ("model", "report", "config", "bundle"):
        with page.expect_download() as event:
            page.click("#download-" + key)
        event.value.save_as(directory / key)
    config = json.loads((directory / "config").read_bytes())
    report = json.loads((directory / "report").read_bytes())
    assert (
        report["model_sha256"]
        == config["sha256"]
        == hashlib.sha256((directory / "model").read_bytes()).hexdigest()
    )
    assert report["improved"] and report["selected"]["bytes"] < report["baseline"]["bytes"]
    with ZipFile(directory / "bundle") as z:
        assert z.read("model.onnx") == (directory / "model").read_bytes()
        assert z.read("config.json") == (directory / "config").read_bytes()
    page.click("#deploy")
    expect(page.locator("#try")).to_be_visible(timeout=30000)
    page.click("#try")
    expect(page.locator("#preview")).to_contain_text("scores")
    page.reload()
    expect(page.locator("#endpoint")).to_be_visible()
    first_url = page.locator("#endpoint").get_attribute("href")
    page.locator("label:has(#source-tensor)").click()
    page.set_input_files("#model", ROOT / "demo/digits.onnx")
    page.set_input_files("#sample", ROOT / "demo/digits.npz")
    page.select_option("#classification", "scores")
    page.select_option("#objective", "size")
    page.click("#start")
    expect(page.locator("#deploy")).to_be_enabled(timeout=30000)
    page.click("#deploy")
    expect(page.locator("#rollback")).to_be_visible(timeout=30000)
    assert page.locator("#endpoint").get_attribute("href") != first_url
    page.click("#rollback")
    expect(page.locator("#deploy")).to_be_enabled(timeout=30000)
    page.click("#try")
    expect(page.locator("#preview")).to_contain_text("digit")
    page.click("#stop")
    expect(page.locator("#live")).to_be_hidden()
    assert not page.locator("#notice").inner_text()


def live_retrieval(page, directory):
    upload = directory / "文档检索"
    page.locator("label:has(#source-retrieval)").click()
    with page.expect_download() as event:
        page.click("#fruit")
    with ZipFile(event.value.path()) as z:
        assert set(z.namelist()) == {
            "source.onnx",
            "tokenizer.json",
            "documents.json",
            "queries.json",
        }
        z.extractall(upload)
    page.set_input_files("#model", upload / "source.onnx")
    for field in ("tokenizer", "documents", "queries"):
        page.set_input_files("#" + field, upload / (field + ".json"))
    page.uncheck("#int8")
    page.select_option("#objective", "latency")
    page.click("#start")
    # The previous tensor run may still be visible while the upload is pending.
    expect(page.locator("#context")).to_contain_text("Top 3", timeout=30000)
    expect(page.locator("#deploy")).to_be_enabled()
    with page.expect_download() as event:
        page.click("#download-report")
    report = json.loads(event.value.path().read_bytes())
    assert report["mode"] == "retrieval"
    assert (
        report["source_sha256"] == hashlib.sha256((upload / "source.onnx").read_bytes()).hexdigest()
    )
    assert (
        report["retrieval"]["query_sha256"]
        == hashlib.sha256((upload / "queries.json").read_bytes()).hexdigest()
    )
    assert report["retrieval"]["documents"] == 3 and report["retrieval"]["queries"] == 4
    page.click("#deploy")
    expect(page.locator("#query")).to_be_visible(timeout=30000)
    expect(page.locator("#method")).to_have_text("POST /search")
    # An unseen, repeated token yields two tied documents below the best match.
    page.fill("#query", "香蕉 香蕉")
    page.click("#try")
    expect(page.locator("#preview")).to_contain_text("香蕉")
    results = json.loads(page.locator("#preview").inner_text())
    assert [item["id"] for item in results] == ["banana", "apple", "pear"]
    assert results[0]["text"] == "香蕉" and results[0]["score"] == 1.0
    page.click("#stop")
    expect(page.locator("#live")).to_be_hidden()
    assert not page.locator("#notice").inner_text()


def main():
    with (
        running_studio() as url,
        tempfile.TemporaryDirectory() as folder,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(
            executable_path=os.environ.get("LOCAL_CHROME") or None,
            args=["--disable-background-networking", "--disable-component-update"],
        )
        page = browser.new_page()
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda r: errors.append(r.url) if urlparse(r.url).hostname != "127.0.0.1" else None,
        )
        try:
            live_ui(page, url, Path(folder))
            live_retrieval(page, Path(folder))
        finally:
            if not page.is_closed():
                print(page.locator("#notice").text_content(timeout=1500), errors)
            browser.close()
        assert not errors
        print(
            "Local demo, CPU upload, downloads, deployment, prediction, rollback, retrieval and stop passed."
        )


if __name__ == "__main__":
    main()
