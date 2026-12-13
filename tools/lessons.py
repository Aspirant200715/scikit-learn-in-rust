"""Run the rendered lesson snippets. Requires Chrome, Playwright and an installed wheel."""
import json
import subprocess
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
SITE = TARGET / "site"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def examples(url):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url + "#python-api", wait_until="networkidle")
        count = sum(r.get("python", False) for r in json.loads((SITE / "estimators.json").read_text()))
        assert page.locator("#source").input_value() == "python"
        assert page.locator("#matches").text_content().endswith(f"of {count} estimators")
        snippets = []
        for width in [1280, 390]:
            page.set_viewport_size({"width": width, "height": 850})
            page.locator("#offset").fill("10")
            page.locator("#svd").click()
            assert "(10, 0) · error 3.00" in page.locator("#projectionResult").text_content()
            page.locator("#offset").fill("1")
            assert "(0, 3) · error 1.00" in page.locator("#projectionResult").text_content()
            page.locator("#pca").click()
            assert "(1, 3) · error 0.00" in page.locator("#projectionResult").text_content()
            for button in page.locator(".lessons button").all():
                button.click()
                assert button.get_attribute("aria-pressed") == "true"
                pair = []
                for language in ["rust", "python"]:
                    page.locator("#" + language).click()
                    pair.append(page.locator("#sample").text_content())
                    assert page.evaluate("document.documentElement.scrollWidth") <= width
                if width == 1280:
                    snippets.append(pair)
        assert snippets and not errors, errors
        browser.close()
        return snippets


def run(snippets):
    with TemporaryDirectory(dir=TARGET) as directory:
        path = Path(directory)
        (path / "Cargo.toml").write_text(
            '[workspace]\n[package]\nname="lessons"\nversion="0.0.0"\nedition="2024"\n'
            '[dependencies]\nscikit-learn-in-rust={path="../.."}\n[lib]\npath="lib.rs"\n'
        )
        (path / "Cargo.lock").write_bytes((ROOT / "Cargo.lock").read_bytes())
        tests = []
        for n, (rust, python) in enumerate(snippets, 1):
            tests.append(f"mod lesson_{n} {{\n{rust}\n#[test] fn example() {{ main().unwrap(); }}\n}}")
            subprocess.run([sys.executable, "-c", python], check=True, timeout=30, stdout=subprocess.PIPE)
        (path / "lib.rs").write_text("\n".join(tests))
        subprocess.run(["cargo", "test", "--lib", "--offline", "--quiet", "--target-dir", str(TARGET)],
                       cwd=path, timeout=180, check=True)
        print(f"Ran {len(tests)} lessons in Rust and Python; checked desktop and mobile layouts.")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=SITE)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        snippets = examples(f"http://127.0.0.1:{server.server_port}/")
        server.shutdown()
    run(snippets)
