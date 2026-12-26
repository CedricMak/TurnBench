"""Exercise the shipped review and the lab UI offline. No HTTP server or model."""

import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1"
WORKLOADS = ((1, 1), (8, 1), (32, 1), (64, 1), (32, 4))
WIDTHS = (320, 375, 850, 900, 1320)


def evidence(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf8"))


def check_comparisons(page):
    """Compute the expected deltas independently from the original measurements."""
    page.click("#details summary")
    for host in ("intel", "intel-dedicated", "epyc"):
        page.select_option("#platform", host)
        runs = evidence(f"{host}-matrix.json")["runs"]
        for clients, copies in WORKLOADS:
            page.select_option("#level", f"{clients},{copies}")
            rows = [
                r for r in runs if (r["concurrency"], r["copies"]) == (clients, copies)
            ]
            assert page.locator("#trials tbody tr").count() == len(rows) == 6
            for base in ("packed", "baseline"):
                page.select_option("#baseline", base)
                for style in ("control", "match"):
                    assert page.locator(f"#trials tbody tr.{style}").count() == 2
                for metric in ("qps", "p95"):
                    page.click(f"[data-key={metric}]")
                    values = {
                        name: median(r[metric] for r in rows if r["config"] == name)
                        for name in (base, "hybrid")
                    }
                    delta = 100 * (values["hybrid"] / values[base] - 1)
                    caption = page.inner_text("#verdict")
                    assert f"{delta:+.1f}%" in caption, (
                        host,
                        clients,
                        copies,
                        base,
                        metric,
                        delta,
                        caption,
                    )


def check_layout(page):
    buttons = page.locator("#cases button")
    assert buttons.count() == 5
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 880})
        for lang in ("zh-CN", "en"):
            assert page.locator("html").get_attribute("lang") == lang
            for i in range(buttons.count()):
                buttons.nth(i).click()
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                ), (width, lang, i)
                assert page.locator(".bar").count() > 0
                assert page.locator("#export").is_hidden()
                assert page.locator("#details").is_visible()
            page.click("#lang")


def check_lab(page, reference, errors):
    report = evidence("epyc-goals.json")[0]
    template = (ROOT / "lab.html").read_text(encoding="utf8")
    job = {}

    def respond(route):
        request = route.request
        path = request.url.removeprefix(ORIGIN)
        if path == "/lab":
            return route.fulfill(body=template, content_type="text/html")
        if path == "/lab/reference":
            return route.fulfill(json=reference)
        if path == "/lab/jobs" and request.method == "POST":
            job.update(
                id="case1", status="running", goal=request.post_data_json, events=[]
            )
            return route.fulfill(json=job, status=202)
        if path == "/lab/jobs":
            active = job["id"] if job.get("status") == "running" else None
            return route.fulfill(
                json={
                    "host": report["host"],
                    "active": active,
                    "jobs": [job] if job else [],
                }
            )
        if path == "/lab/jobs/case1":
            if request.method == "DELETE":
                job["status"] = "cancelled"
            return route.fulfill(json=job)
        if path == "/lab/jobs/case1/export":
            return route.fulfill(
                json=report,
                headers={"Content-Disposition": 'attachment; filename="trial.json"'},
            )
        errors.append(request.url)
        route.abort()

    page.route("**/*", respond)
    page.goto(ORIGIN + "/lab")
    page.wait_for_selector(".bar")
    page.click("#start")
    page.click("#cancel")
    page.wait_for_selector("[data-status=cancelled]")
    assert job["status"] == "cancelled"
    page.select_option("#traffic", "burst")
    page.fill("#slo", "500")
    page.click("#start")
    page.wait_for_selector("#cancel")
    assert job["goal"] == report["goal"]
    events = [dict(r, event="trial", at=i) for i, r in enumerate(report["runs"])]
    job.update(status="complete", report=report, events=events)
    page.reload()
    page.wait_for_selector("#export")
    assert page.input_value("#traffic") == "burst"
    assert page.input_value("#slo") == "500"
    assert page.locator("#log li").count() == len(events)
    with page.expect_download() as download:
        page.click("#export")
    assert json.loads(download.value.path().read_text(encoding="utf8")) == report
    page.select_option("#history", "")
    page.wait_for_selector("#level")


def main():
    errors = []
    with (
        TemporaryDirectory(prefix="TurnBench offline ") as folder,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(
            executable_path=os.getenv("LOCAL_CHROME") or None,
            args=["--disable-background-networking", "--disable-component-update"],
        )
        context = browser.new_context(offline=True, service_workers="block")
        context.set_default_timeout(8000)
        context.on("weberror", lambda e: errors.append(str(e.error)))
        review = context.new_page()
        with ZipFile(ROOT / "demo/TurnBench-offline.zip") as archive:
            assert archive.namelist() == ["TurnBench.html"]
            page = Path(folder) / "TurnBench.html"
            page.write_bytes(archive.read("TurnBench.html"))
        url = page.resolve().as_uri()
        review.on(
            "request", lambda req: errors.append(req.url) if req.url != url else None
        )
        review.goto(url)
        check_comparisons(review)
        check_layout(review)
        check_lab(context.new_page(), review.evaluate("replay.reference"), errors)
        browser.close()
    assert not errors, errors
    print(
        "Offline checks passed: 60 comparisons, 5 viewport widths, both languages, cancellation, reload and export."
    )


if __name__ == "__main__":
    main()
