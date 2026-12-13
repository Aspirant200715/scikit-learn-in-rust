"""Save the lab's default PNGs and prepare WebP previews for browsers without WebGL."""
from argparse import ArgumentParser
from functools import partial
from http.server import ThreadingHTTPServer
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright

from lessons import Handler, ROOT, SITE, TARGET


def export(url, selected):
    originals, posters = TARGET / "figures", ROOT / "docs" / "figures"
    originals.mkdir(exist_ok=True)
    posters.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1320, "height": 900}, reduced_motion="reduce")
        page.goto(url + "#models", wait_until="networkidle")
        page.locator("#mesh").wait_for(state="visible", timeout=5000)
        keys = page.locator("#modelSelect option").evaluate_all("opts => opts.map(o => o.value)")
        if unknown := set(selected) - set(keys):
            raise SystemExit(f"Unknown models: {unknown}")
        for key in selected or keys:
            page.locator("#modelSelect").select_option(key)
            with page.expect_download() as save:
                page.locator("#saveFigure").click()
            path = originals / f"{key}.png"
            save.value.save_as(path)
            with Image.open(path) as image:
                assert image.size == (1440, 1244)
                # The interactive figure supplies a live caption below the image.
                plot = image.crop((0, 128, 1440, 1104)).convert("RGB")
                plot.resize((1080, 732), Image.Resampling.LANCZOS).save(
                    posters / f"{key}.webp", quality=90, method=6)
            print(f"Exported {key}")
        browser.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Model IDs, e.g. kde tree (default: all)")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=SITE)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        export(f"http://127.0.0.1:{server.server_port}/", args.models)
        server.shutdown()
