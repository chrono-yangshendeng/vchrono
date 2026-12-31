"""Offline desktop and mobile interaction checks against the actual artifact."""

import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def exercise(browser, width, mode, dest):
    context = browser.new_context(
        offline=True, color_scheme=mode, viewport={"width": width, "height": 950}
    )
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda req: errors.append(req.url) if req.url.startswith("http") else None,
    )
    page.set_default_timeout(12000)
    page.goto((ROOT / "index.html").as_uri())
    page.wait_for_selector("#chart .hit")
    for name in ("speed", "ablation", "quality", "watch", "audit"):
        if name != "speed":
            page.click(f'nav a[href="#{name}"]')
        page.wait_for_selector(f"#{name}:visible")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"), name
        if name == "watch":
            page.wait_for_selector("#play:enabled")
        page.screenshot(path=dest / f"{name}-{width}.png")
        if name == "speed":
            page.click('[data-set="all"]')
            assert page.locator('#chart [data-id="gb200_e_sg_u8"]').count() == 1
            assert page.locator('#chart [data-id="gb200_e_sg_u4_15s"]').count() == 1
            assert "1344×768" in page.inner_text("#compare")
            assert page.locator('#chart [data-id^="dual_"]').count() == 2
            assert page.locator('[data-zoom="efficiency_5s"]').count() == 1
            page.select_option("#heat", "paired")
            assert page.locator('#chart [data-id="D_P02_15s_720_prime"]').count() == 1
            assert page.locator('#chart [data-id="P15_P02_15s_720"]').count() == 1
            assert not page.locator('#chart [data-id$="_repeat"]').count()
            assert not page.locator('#chart [data-id^="public_"]').count()
            page.select_option("#heat", "warm")
            assert page.locator('#chart [data-id="D_P02_15s_720_repeat"]').count() == 1
            assert (
                page.locator('#chart [data-id="R4B_P02_10s_720_repeat"]').count() == 1
            )
            page.select_option("#metric", "cost")
            page.fill("#price", "8")
            assert "$8.00" in page.inner_text("#clock")
            before = page.locator("#chart .hit").count()
            page.click("#legend input")
            assert page.locator("#chart .hit").count() < before
            page.click("#legend input")
            page.select_option("#heat", "first")
            assert not page.locator('#chart [data-id^="dual_"]').count()
            page.select_option("#window", "all")
            page.select_option("#sec", "2")
            assert "RBA Dense" in page.inner_text("#compare")
            page.select_option("#window", "540")
            assert page.locator("#chart .hit").count() > 0
            assert page.input_value("#sec") == "10" and page.is_disabled("#sec")
            assert "1344×768" not in page.inner_text("#compare")
            page.select_option("#window", "main")
            page.click('[data-zoom="scaling"]')
            page.wait_for_selector("dialog[open]")
            page.keyboard.press("Escape")
            with page.expect_download() as download:
                page.click("#csv")
            assert download.value.suggested_filename == "measurements.csv"
        if name == "ablation":
            assert page.locator("#steps i").count() == 16
        if name == "quality":
            assert "0.0610" in page.inner_text("#medians")
            assert "-0.0394" in page.inner_text("#contrasts")
            assert "10/12" in page.inner_text("#contrasts")
            page.select_option("#reference", "S")
            assert "0.1878" in page.inner_text("#medians")
            page.select_option("#score", "pcm_cos")
            page.select_option("#utterance", "P09_5")
            assert "Max" in page.inner_text("#transcripts")
            page.click('#heatmap [data-view="P02_5"]')
            page.wait_for_selector("#watch:visible")
        if name == "watch":
            page.select_option("#case", "P02_10")
            page.wait_for_selector("#play:enabled")
            page.locator("#viewer select").nth(3).select_option("R4B")
            page.wait_for_selector("#play:enabled")
            assert page.input_value("#quad") == "manual"
            assert "undefined" not in page.locator("#prompt").text_content()
            page.select_option("#case", "P02_15")
            page.wait_for_selector("#play:enabled")
            assert page.locator("#viewer select").nth(2).input_value() == "P15"
            page.select_option("#quad", "1")
            page.wait_for_selector("#play:enabled")
            assert page.locator("#viewer select").nth(2).input_value() == "R4B_repeat"
            assert "undefined" not in page.locator("#prompt").text_content()
            page.click("#cue button:last-child")
            page.wait_for_function(
                "Array.from(document.querySelectorAll('video')).every(v=>!v.seeking&&Math.abs(v.currentTime-13.64)<.04)"
            )
            page.screenshot(path=dest / f"long-{width}.png")
            page.select_option("#case", "P10_5")
            page.wait_for_selector("#play:enabled")
            assert page.locator("#viewer video").count() == 4
            for value, expected in (
                ("1", ["D", "P", "O", "ON"]),
                ("2", ["S", "SF", "SU", "S4B"]),
                ("0", ["D", "H", "P", "S4B"]),
            ):
                page.select_option("#quad", value)
                page.wait_for_selector("#play:enabled")
                assert (
                    page.locator("#viewer select").evaluate_all(
                        "els=>els.map(el=>el.value)"
                    )
                    == expected
                )
            page.locator(".tileHead button").nth(1).click()
            assert (
                page.locator("#viewer video").evaluate_all(
                    "vs=>vs.filter(v=>!v.muted).length"
                )
                == 1
            )
            page.click("#play")
            page.wait_for_function(
                "Array.from(document.querySelectorAll('video')).every(v=>v.currentTime>.22)"
            )
            page.click("#play")
            page.click("#cue button:first-child")
            page.click("#next")
            page.wait_for_function(
                "Array.from(document.querySelectorAll('video')).every(v=>!v.seeking)"
            )
            times = page.locator("video").evaluate_all("vs=>vs.map(v=>v.currentTime)")
            assert max(times) - min(times) < 0.045 and min(times) > 0.55
            page.click("#blind")
            assert not page.locator("#reveal").is_visible()
            assert page.locator("#quad").is_disabled()
            page.click("#blind")
            assert page.locator("#reveal").is_visible()
        if name == "audit":
            page.fill("#search", "P_P02_10s_720")
            page.click("#records [data-record='P_P02_10s_720']")
            assert "sparse_calls" in page.inner_text("#raw")
    assert not errors, errors
    context.close()
    print(width, mode, "passed")


if __name__ == "__main__":
    with sync_playwright() as pw:
        app = os.environ.get("BROWSER")
        if not app:
            app = next(
                (Path.home() / "Library/Caches/ms-playwright").glob(
                    "chromium-*/chrome-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
                ),
                None,
            )
        browser = pw.chromium.launch(executable_path=app, args=["--disable-gpu"])
        out = Path(tempfile.mkdtemp(prefix="b1-web-"))
        print(out, flush=True)
        exercise(browser, 1400, "light", out)
        exercise(browser, 390, "dark", out)
        browser.close()
