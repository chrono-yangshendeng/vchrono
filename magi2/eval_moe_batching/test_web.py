"""Exercise the self-contained file:// report without HTTP or a development server."""

from playwright.sync_api import sync_playwright

from check_env import HERE
from run import load


def check(browser, width):
    page = browser.new_page(viewport={"width": width, "height": 880}, offline=True)
    errors, external = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: external.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(12000)
    page.goto((HERE / "index.html").as_uri())
    folder = HERE / "test-artifacts"
    folder.mkdir(exist_ok=True)

    def capture(name):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=folder / f"{name}-{width}.png")

    def tab(name):
        page.locator(f"[data-tab={name}]").click()
        assert page.locator(f"#{name}").is_visible()

    def media_ready(condition):
        # wait_for_function compiles its predicate with eval, disabled by this
        # report's CSP. Observe browser media events in an already compiled function.
        page.evaluate(f"""() => new Promise((resolve, reject) => {{
            const deadline = performance.now() + 10000;
            function check() {{
                if ({condition}) return resolve(true);
                if (performance.now()>deadline) return reject(new Error(
                    `media: ${{movie.readyState}} @ ${{movie.currentTime}}, audio: ${{track.readyState}} @ ${{track.currentTime}}`
                ));
                requestAnimationFrame(check);
            }}
            check();
        }})""")

    assert page.locator("#summary b").count() == 3
    capture("scale")
    page.select_option("#series", "initial")
    page.select_option("#case", "mixed_540p10_fa_off")
    assert page.locator("#curve tbody tr").count() == 3
    page.locator("[data-chart='03'] button").click()
    assert page.locator("#zoom").is_visible()
    page.keyboard.press("Escape")
    tab("operators")
    assert page.locator(".stackrow").count() == 16
    page.select_option("#step", "1")
    assert "w4a16" in page.locator("#expertTable").inner_text()
    capture("operators")
    tab("cost")
    page.select_option("#costFilter", "h3")
    assert page.locator("#costTable tbody tr").count() == 9
    original = float(page.locator("#costTable td.em").first.inner_text())
    page.locator("[data-price='6']").click()
    assert abs(float(page.locator("#costTable td.em").first.inner_text()) - original * 1.5) < 0.02
    page.select_option("#costFilter", "all")
    assert page.locator("#costTable tbody tr").count() == len(load(HERE / "cost.json"))
    page.select_option("#sort", "latency_s")
    capture("cost")
    tab("quality")
    page.locator("[data-scene=P01]").click()
    media_ready("movie.readyState >= 2 && track.readyState >= 1")
    page.locator("[data-seek='4.88']").click()
    media_ready("!movie.seeking && Math.abs(movie.currentTime - 4.88) < .05")
    page.select_option("#sound", "2")
    media_ready("track.readyState >= 1 && Math.abs(movie.currentTime-track.currentTime)<.1")
    page.evaluate("movie.play()")
    media_ready("!track.paused && movie.currentTime > 5")
    page.evaluate("movie.pause()")
    media_ready("track.paused")
    capture("quality")
    page.locator("[data-scene=P07]").click()
    assert page.locator("#player").is_hidden()
    tab("records")
    assert page.locator("#allRows tbody tr").count() >= 9
    with page.expect_download() as download:
        page.locator("#exports a[download='measurements.csv']").click()
    assert download.value.path().read_bytes() == (HERE / "measurements.csv").read_bytes()
    assert not errors and not external, (errors, external)
    page.close()
    print(width, "px: tab, chart, cost, media, CSV and offline checks passed")


if __name__ == "__main__":
    with sync_playwright() as pw:
        instance = pw.chromium.launch(headless=True)
        try:
            for size in (1440, 390):
                check(instance, size)
        finally:
            instance.close()
