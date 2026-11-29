from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = ROOT / "docs" / "screenshots"

EXPECTED_FILES = {
    "01-onboarding-1440-light.png",
    "01-onboarding-1440-dark.png",
    "02-chat-answer-citations-1440-light.png",
    "02-chat-answer-citations-1440-dark.png",
    "03-tool-timeline-1440-light.png",
    "04-error-card-1440-light.png",
    "05-settings-dialog-1440-light.png",
    "06-sources-panel-1440-light.png",
    "07-mobile-390-chat-light.png",
    "07-mobile-390-chat-dark.png",
    "08-mobile-390-sidebar-open-light.png",
}

THEME_PAIRS = (
    ("01-onboarding-1440-light.png", "01-onboarding-1440-dark.png"),
    ("02-chat-answer-citations-1440-light.png", "02-chat-answer-citations-1440-dark.png"),
    ("07-mobile-390-chat-light.png", "07-mobile-390-chat-dark.png"),
)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(path: Path) -> float:
    with Image.open(path) as image:
        return ImageStat.Stat(image.convert("L")).mean[0]


def _deviation(path: Path) -> float:
    with Image.open(path) as image:
        return ImageStat.Stat(image.convert("L")).stddev[0]


def test_screenshot_set_has_expected_states_and_no_legacy_files():
    actual = {path.name for path in SCREENSHOT_DIR.glob("*.png")}
    assert actual == EXPECTED_FILES
    assert not list(SCREENSHOT_DIR.glob("phase3-*.png"))
    assert not list(SCREENSHOT_DIR.glob("phase4-*.png"))


def test_all_screenshots_have_distinct_hashes():
    hashes = [_hash(path) for path in sorted(SCREENSHOT_DIR.glob("*.png"))]
    assert len(hashes) == len(set(hashes)) == len(EXPECTED_FILES)


def test_screenshots_are_not_blank():
    for path in SCREENSHOT_DIR.glob("*.png"):
        assert _deviation(path) > 3, f"blank screenshot: {path.name}"


def test_light_and_dark_screenshots_differ():
    for light_name, dark_name in THEME_PAIRS:
        light = _mean(SCREENSHOT_DIR / light_name)
        dark = _mean(SCREENSHOT_DIR / dark_name)
        assert light - dark > 8, f"theme difference too small: {light_name} vs {dark_name}"


def test_screenshot_script_uses_offline_demo_flags_and_colors():
    source = (ROOT / "scripts" / "screenshots.py").read_text(encoding="utf-8")
    assert 'env["KS_DEMO"] = "1"' in source
    assert "color_scheme=spec[\"theme\"]" in source
    assert "demo_state" in source
    assert "verify_outputs" in source
