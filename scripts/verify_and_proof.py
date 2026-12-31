"""Exercise the actual controls and capture all four camera takes in Chrome."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".scratch" / "captures"
CONTEXT_PROBE = """
window.__contexts = [];
for (const C of [HTMLCanvasElement, OffscreenCanvas]) {
  const original = C.prototype.getContext;
  C.prototype.getContext = function(type, ...args) {
    window.__contexts.push(type);
    return original.call(this, type, ...args);
  };
}
"""


def verify(page, base):
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.add_init_script(CONTEXT_PROBE)
    metrics = {}

    def stats():
        return page.evaluate("window.__arrowApp.getStats()")

    def settle(frames):
        page.wait_for_function("n => window.__arrowApp.getStats().frameCount >= n",
                               arg=stats()["frameCount"] + frames)

    for count in (1048576, 2097152):
        page.goto(f"{base}/?particles={count}")
        page.wait_for_function("window.__arrowApp?.ready")
        settle(60)
        state = stats()
        assert state["particleCount"] == count and state["neuralLight"]
        assert state["flowMode"] == "neural" and state["lightBytes"] == 368
        metrics[str(count)] = state
        if count == 1048576:
            page.get_by_role("button", name="Analytic").click()
            settle(60)
            assert stats()["flowMode"] == "analytic" and stats()["neuralLight"]
            metrics["analytic"] = stats()
            page.screenshot(path=OUT / "analytic.png")
            page.get_by_role("button", name="Neural", exact=True).click()
            page.get_by_role("button", name="Pause").click()
            page.evaluate("window.__arrowApp.prepareDeterministic(4.5)")
            # Repaint the exact same instant after each user action.
            for name in ("on", "off", "restored"):
                if name != "on":
                    page.get_by_role("button", name="Neural Light").click()
                assert stats()["neuralLight"] == (name != "off")
                assert stats()["flowMode"] == "neural"
                page.evaluate("window.__arrowApp.renderAtTime(4.5)")
                page.screenshot(path=OUT / f"light-{name}.png")

            # Exclude controls so button styling cannot pass the lighting check.
            def scene(name):
                return Image.open(OUT / f"light-{name}.png").convert("RGB").crop((0, 50, 1280, 640))

            assert ImageChops.difference(scene("on"), scene("off")).getbbox()
            assert not ImageChops.difference(scene("on"), scene("restored")).getbbox()
            for take in range(1, 5):
                page.locator(f'[data-take="{take}"]').click()
                assert stats()["take"] == take
                page.evaluate("window.__arrowApp.renderAtTime(4.5)")
                page.screenshot(path=OUT / f"take-{take}.png")
        contexts = page.evaluate("window.__contexts")
        assert set(contexts) == {"webgpu"}, contexts
        assert not errors, errors
    print(json.dumps(metrics, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as pw:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome", headless=False)
        try:
            verify(browser.new_page(viewport={"width": 1280, "height": 720}),
                   f"http://127.0.0.1:{server.server_port}")
        finally:
            browser.close()
            server.shutdown()
