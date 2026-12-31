"""Open the actual report from disk. Requires Playwright and an H.264/AAC browser for media checks."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def inspect(page, output, mode, width, partial):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda request: errors.append(request.url) if request.url.startswith("http") else None)
    page.set_default_timeout(12000)
    page.goto((ROOT / "index.html").as_uri())
    tag = f"{width}-{mode}"
    page.wait_for_selector("#chart .datum")
    print(
        tag,
        "H.264:",
        page.eval_on_selector("#va", """m=>m.canPlayType('video/mp4; codecs="avc1.42E01E,mp4a.40.2"')"""),
    )
    for i, section in enumerate(("perf", "records", "loss", "watch")):
        if i:
            page.click(f'nav a[href="#{section}"]')
        page.wait_for_selector(f"#{section}:visible")
        assert not page.evaluate("document.documentElement.scrollWidth > innerWidth+1"), section
        if section == "perf":
            page.screenshot(path=output / f"perf-{tag}.png", full_page=True)
            assert page.locator('[data-series="preview"]').count() == 1
            page.click('[data-choice="cards"]')
            assert page.locator("#chart path.datum").count() == 4
            assert not page.locator('[data-series="preview"]').count()
            for key in ("throughput", "per_gpu", "peak", "power", "cost", "time"):
                page.select_option("#metric", key)
                assert page.locator("#chart .datum").count() > 0
            page.fill("#price", "7.5")
            page.locator("#price").blur()
            assert "7.50" in page.inner_text("#chartNote")
            page.click('[data-choice="5"]')
            assert page.locator("#chart path.datum").count() == 0
            page.click('[data-series="H4"]')
            page.click('[data-series="H4"]')
            page.click('[data-choice="time"]')
        elif section == "records":
            if not partial:
                assert "126 / 126" in page.inner_text("#scope")
                assert page.locator('#repro a[href^="blob:"]').count() >= 8
            with page.expect_download() as result:
                page.click("#downloadCsv")
            assert result.value.suggested_filename == "measurements.csv"
            assert result.value.path().read_bytes() == (ROOT / "measurements.csv").read_bytes()
            assert page.locator("#recordsTable tbody a").first.get_attribute("href").startswith("blob:")
            page.select_option("#sourceFilter", "external")
            assert page.locator("#recordsTable tbody tr").count() == 4
            page.fill("#search", "nonsense")
            assert not page.locator("#recordsTable tbody tr").count()
        elif section == "loss":
            page.select_option("#ablationLen", "10")
            page.click('[data-choice="P10"]')
            if not partial:
                assert page.locator("#lossTable tbody tr").count() >= 1
                assert page.locator("#sweep table").nth(1).locator("tbody tr").count() == 7
                page.screenshot(path=output / f"loss-{tag}.png")
                page.select_option("#ablationLen", "15")
                page.select_option("#ablationGroup", "MW")
                assert "0.799946" in page.inner_text("#lossTable")
                for sheet in ("edge_10s", "edge_15s", "recheck", "diagnostic"):
                    page.click(f'[data-choice="{sheet}"]')
                    page.locator("#frameImage").scroll_into_view_if_needed()
                    page.wait_for_function("document.querySelector('#frameImage').naturalWidth >= 2000")
        else:
            if partial:
                continue
            page.wait_for_selector("#play:enabled")
            page.click("#play")
            page.wait_for_function("document.querySelector('#va').currentTime > .35")
            page.click('[data-audio="1"]')
            page.wait_for_function(
                """Array.from(document.querySelectorAll('video')).filter(v=>!v.muted).length===1"""
            )
            page.click("#play")
            drift = page.evaluate(
                "Math.abs(document.querySelector('#va').currentTime-document.querySelector('#vb').currentTime)"
            )
            assert drift < 0.12, drift
            page.select_option("#scene", "P08")
            assert "最强谱峰" in page.inner_text("#sceneNotes")
            assert page.locator("#sceneNotes a").first.get_attribute("href").startswith("blob:")
            page.select_option("#scene", "P02")
            page.select_option("#clipLen", "10")
            page.wait_for_selector("#play:enabled")
            page.locator("#cues button").nth(1).click()
            # Metadata and the timeline update before the new video frames arrive.
            page.wait_for_function(
                """() => [...document.querySelectorAll("video")].every(v =>
                    v.paused && !v.seeking && v.readyState >= 2 &&
                    Math.abs(v.currentTime - 3.8) < 0.04)"""
            )
            page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
            page.screenshot(path=output / f"watch-{tag}.png")
            if (ROOT / "native" / "MD3S6_P02_10s_720.mp4").is_file():
                page.check("#original")
                page.select_option("#modelB", "MD3S6")
                page.wait_for_selector("#play:enabled")
                assert "MD3S6_P02" in page.locator("#vb").get_attribute("src")
                page.select_option("#clipLen", "15")
                page.select_option("#scene", "P10")
                page.wait_for_selector("#play:enabled")
                assert not page.locator("#panelVerdicts").is_visible()
                assert page.locator("#modelA option").count() == 4
            page.click("#blind")
            assert page.input_value("#clipLen") == "10"
            assert not page.is_checked("#original")
            assert not page.locator("#modelA").is_visible()
            assert not page.locator("#unmasked").is_visible()
            page.wait_for_selector("#play:enabled")
            voted_scene = page.input_value("#scene")
            for sel in page.locator("#voteRows select").all():
                sel.select_option("A")
            page.click("#vote")
            page.click("#blind")
            assert page.locator("#exportVotes").is_visible()
            assert page.locator("#localVotes").is_visible()
            with page.expect_download() as result:
                page.click("#exportVotes")
            assert result.value.suggested_filename == "review-votes.json"
            (vote,) = json.loads(result.value.path().read_text())
            assert vote["scene"] == voted_scene and vote["votes"] == ["A"] * 5
            assert vote["outcome"] == ("W" if vote["sides"] == vote["pair"] else "L")
    assert not errors, errors
    print(tag, "OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    dest = Path(tempfile.mkdtemp(prefix="trackA-ui-"))
    print(dest)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("BROWSER"), args=["--disable-gpu"])
        for w, theme in [(1370, "light"), (390, "dark")]:
            page = browser.new_page(viewport={"width": w, "height": 965}, color_scheme=theme)
            inspect(page, dest, theme, w, args.partial)
            page.close()
        browser.close()
