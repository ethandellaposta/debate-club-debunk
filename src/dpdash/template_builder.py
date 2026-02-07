from __future__ import annotations

from pathlib import Path
import re

SECTION_ORDER = [
    "header.html",
    "summary_cards.html",
    "tabs.html",
    "authors.html",
    "sources.html",
    "trends.html",
    "polarization.html",
    "about.html",
]

SCRIPT_ORDER = [
    "core.js",
    "authors.js",
    "domains.js",
    "charts.js",
]

SCRIPT_STYLE_RE = re.compile(r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>", re.DOTALL | re.IGNORECASE)


def assemble_dashboard_template(template_dir: Path) -> str:
    head = (template_dir / "head.html").read_text(encoding="utf-8")
    styles = (template_dir / "styles.css").read_text(encoding="utf-8")

    section_dir = template_dir / "sections"
    body = "\n".join(
        (section_dir / name).read_text(encoding="utf-8") for name in SECTION_ORDER
    )

    vendors = (template_dir / "vendors.html").read_text(encoding="utf-8")
    script_dir = template_dir / "scripts"
    scripts = "\n".join(
        f"<script>\n{(script_dir / name).read_text(encoding='utf-8')}\n</script>"
        for name in SCRIPT_ORDER
    )

    return (
        "<!DOCTYPE html><html lang=\"en\"><head>\n"
        f"{head}\n"
        "<style>\n"
        f"{styles}\n"
        "</style>\n"
        "</head><body>\n"
        "<div class=\"page\">\n"
        f"{body}\n"
        "</div>\n"
        f"{vendors}\n"
        f"{scripts}\n"
        "</body></html>"
    )


def load_dashboard_template(template_path: Path) -> str:
    if template_path.is_dir():
        return assemble_dashboard_template(template_path)
    return template_path.read_text(encoding="utf-8")


def minify_html(html: str) -> str:
    stash: list[str] = []

    def _store(match: re.Match) -> str:
        stash.append(match.group(0))
        return f"__HTML_STASH_{len(stash) - 1}__"

    html = SCRIPT_STYLE_RE.sub(_store, html)
    html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
    html = re.sub(r">\s+<", "><", html)
    html = html.strip()
    for idx, block in enumerate(stash):
        html = html.replace(f"__HTML_STASH_{idx}__", block)
    return html
