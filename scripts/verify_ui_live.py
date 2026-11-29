"""Live-browser verification for Task 4 using a real Streamlit server."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from playwright.sync_api import sync_playwright


BASE_URL = "http://127.0.0.1:8501/"


def verify() -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light")
        page = context.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(BASE_URL, wait_until="networkidle")
        page.wait_for_selector('[data-testid="stChatInput"]', timeout=20000)
        print("chat_input_present:", page.locator('[data-testid="stChatInput"]').count() > 0)
        print("chat_message_widgets:", page.locator('[data-testid="stChatMessage"]').count())
        print("onboarding_present:", page.locator("text=Get started").count() > 0)
        print("sidebar_present:", page.locator('[data-testid="stSidebar"]').count() > 0)
        print("settings_buttons:", page.get_by_role("button", name="Settings").count())

        chat = page.locator('[data-testid="stChatInput"] textarea')
        print("chat_input_disabled_without_key:", chat.is_disabled())
        page.wait_for_timeout(1000)
        print("page_errors:", errors[:3])

        output_dir = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
        output_dir.mkdir(parents=True, exist_ok=True)
        for width, height, scheme in (
            (1440, 900, "light"),
            (1440, 900, "dark"),
            (390, 844, "light"),
            (390, 844, "dark"),
        ):
            shot_context = browser.new_context(
                viewport={"width": width, "height": height}, color_scheme=scheme
            )
            shot_page = shot_context.new_page()
            shot_page.goto(BASE_URL, wait_until="networkidle")
            shot_page.wait_for_timeout(2500)
            if width < 900:
                toggle = shot_page.locator('[data-testid="stSidebarCollapseButton"]')
                if toggle.count() and toggle.is_visible():
                    toggle.click()
                    shot_page.wait_for_timeout(400)
            shot_page.screenshot(
                path=output_dir / f"phase4-{width}-{scheme}.png", full_page=True
            )
            shot_context.close()
            print("screenshot:", f"phase4-{width}-{scheme}.png")
        browser.close()


if __name__ == "__main__":
    verify()
