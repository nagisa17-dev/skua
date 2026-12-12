from __future__ import annotations

from pathlib import Path

_BASE = Path(__file__).resolve().parents[2] / "src" / "skua" / "review"


def test_review_html_has_grid_and_focus_containers():
    html = (_BASE / "templates" / "review.html").read_text(encoding="utf-8")
    assert 'id="grid"' in html
    assert 'id="focus"' in html
    assert 'id="help-overlay"' in html
    assert "/static/app.js" in html
    assert "/static/app.css" in html


def test_app_js_implements_keymap_and_api_calls():
    js = (_BASE / "static" / "app.js").read_text(encoding="utf-8")
    for token in [
        "/api/images",
        "/api/verdicts/bulk",
        "/undo",
        "/verdict",
        "ArrowRight",
        "ArrowLeft",
        'case "j"',
        'case "k"',
        'case "p"',
        'case "f"',
        'case "r"',
        'case "u"',
        'case " "',
        'case "z"',
        'case "?"',
    ]:
        assert token in js, f"missing {token!r} in app.js"


def test_app_css_defines_grid_layout():
    css = (_BASE / "static" / "app.css").read_text(encoding="utf-8")
    assert "grid-template-columns" in css
    assert ".card" in css
    assert ".badge" in css
