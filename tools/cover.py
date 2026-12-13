"""Export the README cover using the playbook's local fonts and density illustration.

Optional maintainer tool: install Playwright for Python and Chrome first.
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=DOCS)) as server:
    Thread(target=server.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 540}, device_scale_factor=1.5)
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        page.add_style_tag(content="""
            header, .actions, .strip, section, footer, aside {display:none}
            .hero {height:540px; padding:0; width:89%}
            .intro p {max-width: 520px; font:16px Plex; margin:34px 0 0; color:#c1cbcf}
            .eyebrow {margin-bottom:30px; font-size:14px; letter-spacing:2px}
            h1 {font-size:102px}
            figcaption {font-size:12px}
            body {background:radial-gradient(ellipse at 87% 45%,#1e2327,#101417 65%)}
        """)
        page.locator(".intro p").evaluate("""el => el.textContent =
            'Streaming models  /  Parallel kernels  /  NumPy'""")
        page.locator(".eyebrow").first.evaluate("""el => el.lastChild.textContent =
            'Rust machine learning  •  v0.1'""")
        page.evaluate("document.fonts.ready")
        page.screenshot(path=DOCS / "banner.png")
        browser.close()
    server.shutdown()
