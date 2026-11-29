from pathlib import Path

from playwright.sync_api import sync_playwright


BASE_URL = "http://127.0.0.1:8501/"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def capture(name: str, width: int, height: int, color_scheme: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": width, "height": height},
            color_scheme=color_scheme,
            device_scale_factor=1,
        )
        page = context.new_page()
        page.goto(BASE_URL, wait_until="networkidle")
        page.wait_for_timeout(5000)
        if width < 900:
            collapse_button = page.locator('[data-testid="stSidebarCollapseButton"]')
            if collapse_button.count():
                if collapse_button.is_visible():
                    collapse_button.click()
                    page.wait_for_timeout(500)
        page.screenshot(
            path=OUTPUT_DIR / f"{name}-{width}-{color_scheme}.png",
            full_page=True,
        )
        browser.close()


if __name__ == "__main__":
    for label in ("phase3", "phase4"):
        capture(label, 1440, 900, "light")
        capture(label, 1440, 900, "dark")
        capture(label, 390, 844, "light")
        capture(label, 390, 844, "dark")
