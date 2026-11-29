from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

from PIL import Image, ImageStat
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "screenshots"

STATES = (
    {
        "state": "onboarding",
        "name": "01-onboarding-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Get started", "Add key", "Upload document", "Ask"),
    },
    {
        "state": "onboarding",
        "name": "01-onboarding-1440-dark",
        "width": 1440,
        "height": 900,
        "theme": "dark",
        "markers": ("Get started", "Add key", "Upload document", "Ask"),
    },
    {
        "state": "chat-answer-citations",
        "name": "02-chat-answer-citations-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Grounded answer", "Show more", "Sources", "aurora-handbook.pdf"),
    },
    {
        "state": "chat-answer-citations",
        "name": "02-chat-answer-citations-1440-dark",
        "width": 1440,
        "height": 900,
        "theme": "dark",
        "markers": ("Grounded answer", "Show more", "Sources", "aurora-handbook.pdf"),
    },
    {
        "state": "tool-timeline",
        "name": "03-tool-timeline-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Tool activity", "Knowledge search", "Web search", "Calculator"),
    },
    {
        "state": "error-card",
        "name": "04-error-card-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Authentication rejected", "Retry", "Open settings"),
    },
    {
        "state": "settings-dialog",
        "name": "05-settings-dialog-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Settings", "Model provider", "Embeddings", "Diagnostics", "Requests this session"),
    },
    {
        "state": "sources-panel",
        "name": "06-sources-panel-1440-light",
        "width": 1440,
        "height": 900,
        "theme": "light",
        "markers": ("Sources", "aurora-handbook.pdf", "Show more", "Page 2"),
    },
    {
        "state": "mobile-chat",
        "name": "07-mobile-390-chat-light",
        "width": 390,
        "height": 844,
        "theme": "light",
        "markers": ("Grounded answer", "Sources"),
    },
    {
        "state": "mobile-chat",
        "name": "07-mobile-390-chat-dark",
        "width": 390,
        "height": 844,
        "theme": "dark",
        "markers": ("Grounded answer", "Sources"),
    },
    {
        "state": "mobile-sidebar-open",
        "name": "08-mobile-390-sidebar-open-light",
        "width": 390,
        "height": 844,
        "theme": "light",
        "markers": ("Knowledge base", "Index 2 files", "Tools", "Chats"),
    },
)

THEME_PAIRS = (
    ("01-onboarding-1440-light", "01-onboarding-1440-dark"),
    ("02-chat-answer-citations-1440-light", "02-chat-answer-citations-1440-dark"),
    ("07-mobile-390-chat-light", "07-mobile-390-chat-dark"),
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _wait_for_server(base_url: str, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}_stcore/health", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Streamlit demo server did not become healthy")


def _start_server() -> tuple[subprocess.Popen[str], str]:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}/"
    env = os.environ.copy()
    for key in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "TAVILY_API_KEY",
    ):
        env.pop(key, None)
    env["KS_DEMO"] = "1"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        text=True,
    )
    _wait_for_server(base_url)
    return process, base_url


def _set_sidebar(page, width: int, open_sidebar: bool) -> None:
    sidebar = page.locator('[data-testid="stSidebar"]')
    toggle = page.locator('[data-testid="stSidebarCollapseButton"]')
    is_open = sidebar.count() > 0 and sidebar.is_visible()
    if width >= 900:
        return
    if open_sidebar and not is_open and toggle.count() and toggle.is_visible():
        toggle.click()
        page.wait_for_timeout(600)
    elif not open_sidebar and is_open and toggle.count() and toggle.is_visible():
        toggle.click()
        page.wait_for_timeout(600)


def _assert_markers(page, markers: tuple[str, ...]) -> None:
    for marker in markers:
        locator = page.get_by_text(marker, exact=False)
        locator.first.wait_for(state="visible", timeout=15000)


def _assert_no_streamlit_error(page) -> None:
    for selector in (
        '[data-testid="stException"]',
        '[data-testid="stAlert"][data-alert-type="error"]',
    ):
        locator = page.locator(selector)
        if locator.count() and locator.first.is_visible():
            raise RuntimeError(f"screenshot state rendered a Streamlit error: {selector}")


def _image_summary(path: Path) -> tuple[str, float, float]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        gray = image.convert("L")
        mean = ImageStat.Stat(gray).mean[0]
        deviation = ImageStat.Stat(gray).stddev[0]
    return digest, mean, deviation


def verify_outputs() -> None:
    files = sorted(OUTPUT_DIR.glob("*.png"))
    expected = {f"{item['name']}.png" for item in STATES}
    actual = {path.name for path in files}
    if actual != expected:
        raise RuntimeError(f"screenshot set mismatch: missing={expected - actual}, extra={actual - expected}")

    summaries = {path.name: _image_summary(path) for path in files}
    digests = [summary[0] for summary in summaries.values()]
    if len(digests) != len(set(digests)):
        raise RuntimeError("duplicate screenshot hashes found")

    for name, (_, mean, deviation) in summaries.items():
        if deviation < 3:
            raise RuntimeError(f"screenshot appears blank: {name} (stddev={deviation:.2f})")

    for light_name, dark_name in THEME_PAIRS:
        light_mean = summaries[f"{light_name}.png"][1]
        dark_mean = summaries[f"{dark_name}.png"][1]
        if light_mean - dark_mean < 8:
            raise RuntimeError(
                f"theme difference too small: {light_name}={light_mean:.1f}, "
                f"{dark_name}={dark_mean:.1f}"
            )

    for path in files:
        digest, mean, deviation = summaries[path.name]
        print(
            f"{path.name}: sha256={digest[:12]} mean={mean:.1f} "
            f"stddev={deviation:.1f} size={path.stat().st_size}"
        )


def capture(base_url: str, spec: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": spec["width"], "height": spec["height"]},
            color_scheme=spec["theme"],
            device_scale_factor=1,
        )
        page = context.new_page()
        query = urlencode({"demo_state": spec["state"]})
        page.goto(f"{base_url}?{query}", wait_until="domcontentloaded")
        page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=15000)
        page.get_by_text("Knowledge Studio").first.wait_for(state="visible", timeout=15000)
        page.locator('[data-testid="stSpinner"]').wait_for(state="hidden", timeout=15000)
        _set_sidebar(page, spec["width"], spec["state"] == "mobile-sidebar-open")
        _assert_markers(page, spec["markers"])
        _assert_no_streamlit_error(page)
        page.wait_for_timeout(500)
        target = OUTPUT_DIR / f"{spec['name']}.png"
        page.screenshot(path=target, full_page=True)
        digest, mean, deviation = _image_summary(target)
        print(
            f"{target.name}: state={spec['state']} theme={spec['theme']} "
            f"sha256={digest[:12]} mean={mean:.1f} stddev={deviation:.1f} "
            f"markers={', '.join(spec['markers'])}"
        )
        browser.close()


def main() -> None:
    process, base_url = _start_server()
    try:
        for spec in STATES:
            capture(base_url, spec)
        verify_outputs()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    main()
