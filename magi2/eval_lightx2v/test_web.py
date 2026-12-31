"""Offline browser checks against the final artifact, including audio/seek controls."""

import os
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def exercise(browser, width, mode, dest):
    ctx = browser.new_context(
        offline=True, color_scheme=mode, viewport={"width": width, "height": 960}
    )
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on(
        "request",
        lambda req: errors.append(req.url) if req.url.startswith("http") else None,
    )
    page.set_default_timeout(18000)
    page.goto((ROOT / "index.html").as_uri(), wait_until="domcontentloaded")
    page.wait_for_selector("#plot .dot")
    for tab in ["speed", "trade", "quality", "audit", "watch"]:
        if tab != "speed":
            page.locator(f'nav a[href="#{tab}"]').click()
            page.wait_for_selector(f"#{tab}:visible")
        assert page.evaluate(
            "document.documentElement.scrollWidth <= innerWidth + 1"
        ), tab
        if tab == "watch":
            page.wait_for_selector("#play:enabled")
        page.screenshot(path=dest / f"{tab}-{width}.png")
        if tab == "speed":
            full = page.locator("#plot .dot").count()
            assert full > 45
            assert page.locator("#series [data-line]").count() == 24
            assert "RBA Dense + v5" in page.inner_text("#series")
            page.locator("#series button[data-line]").first.click()
            assert page.locator("#plot .dot").count() < full
            page.select_option("#pool", "lx")
            page.select_option("#metric", "cost")
            page.fill("#price", "0")
            assert "$0.00 " in page.locator("#point").inner_text()
            page.fill("#price", "7")
            page.click("#log")
            page.click("#reset")
            assert page.locator("#plot .dot").count() == full
            page.locator("#speedfig button").first.click()
            page.click("#fit")
            assert page.locator("#zoomimg").evaluate("x=>x.naturalWidth") > 1800
            page.click("#close")
        if tab == "trade":
            page.select_option("#shape", "15_720")
            assert "15 秒未取得 FP8 Dense" in page.inner_text("#wave")
            assert "FP8 Dense Sage2" not in page.inner_text("#ablation")
            page.select_option("#shape", "10_540")
            assert "80%" in page.inner_text("#ablation")
            assert "Progressive" not in page.inner_text("#ablation")
            assert "896×512" in page.inner_text("#wave")
        if tab == "quality":
            page.select_option("#qbase", "fp8")
            assert page.locator("#scores tbody tr").count() == 3
            assert "0.555" in page.inner_text("#scores")
            page.select_option("#qcase", "P11_10s")
            assert page.locator("#scores tbody tr").count() == 0
            assert "没有完整的 FP8" in page.inner_text("#basis")
            page.select_option("#qbase", "bf16")
            page.select_option("#qcase", "common")
            assert "Protect104" in page.inner_text("#scores")
            with page.expect_download() as download:
                page.click("button[data-download=quality]")
            assert download.value.suggested_filename == "quality.csv"
        if tab == "audit":
            page.fill("#query", "P02_10s_720_repeat")
            assert page.locator("#runs [data-id]").count() == 5
            page.locator("#runs [data-id]").first.click()
            assert "steps_s" in page.inner_text("#raw")
            page.fill("#query", "nothing-matches")
            assert "没有匹配记录" in page.inner_text("#raw")
        if tab == "watch":
            page.select_option("#case", "P10_10s")
            page.select_option("#layout", "cross")
            page.wait_for_selector("#play:enabled")
            assert page.locator("#players video").count() == 4
            page.click("[data-audio='2']")
            assert page.evaluate(
                "views.filter(v=>!v.muted).length===1 && !views[2].muted"
            )
            page.locator("#marks button").nth(1).click()
            page.click("#next")
            page.wait_for_function(
                "views.every(v=>Math.abs(v.currentTime-pos()/25)<.02 && !v.seeking)"
            )
            page.select_option("#rate", ".5")
            page.click("#play")
            page.wait_for_function(
                "playing && views.every(v=>!v.paused && v.currentTime>3.10)"
            )
            page.click("#play")
            page.wait_for_function("views.every(v=>v.paused)")
            assert page.evaluate(
                "Math.max(...views.map(v=>v.currentTime))-Math.min(...views.map(v=>v.currentTime)) < .13"
            )
            page.click("#blind")
            assert page.locator("#speechPanel").is_hidden()
            page.click("#reveal")
            assert page.locator("#speechPanel").is_visible()
            page.select_option("#case", "P11_5s")
            page.select_option("#layout", "h3")
            page.wait_for_selector("#play:enabled")
            assert page.evaluate(
                "views.every(v=>v.videoWidth===448 && v.videoHeight===252)"
            )
    assert not errors, errors
    ctx.close()
    print(width, mode, "passed", flush=True)


if __name__ == "__main__":
    with sync_playwright() as pw:
        chrome = os.environ.get("BROWSER") or next(
            (Path.home() / "Library/Caches/ms-playwright").glob(
                "chromium-*/chrome-*/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
            ),
            None,
        )
        target = Path(tempfile.mkdtemp(prefix="b2-web-"))
        print(target, flush=True)
        browser = pw.chromium.launch(executable_path=chrome, args=["--disable-gpu"])
        exercise(browser, 1420, "light", target)
        exercise(browser, 390, "dark", target)
        browser.close()
