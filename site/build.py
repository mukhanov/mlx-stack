#!/usr/bin/env python3
"""Static site generator for MLX Stack — Python 3.12+ standard library only.

Usage: python3 site/build.py

Sources:
  site/pages/*.html   one file per page: front matter (title/description/nav/order)
                      followed by an HTML fragment. Site-internal links use
                      root-relative paths ("/install.html", "/") which are
                      rewritten to the configured base path.
  site/static/        copied verbatim into _site/static/.

Output: site/_site/ — HTML pages, style.css, img/ (screenshots copied from
docs/, never moved), sitemap.xml, robots.txt, 404.html.

Adding a page: drop one .html file into site/pages/ with an `order:` — it
appears in the nav, sitemap and prev/next chain automatically.
"""
from __future__ import annotations

import html
import json
import re
import shutil
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime, timezone
from pathlib import Path

from markdown import render as render_markdown  # site/markdown.py, stdlib only

# --- configuration ---------------------------------------------------------
BASE_URL = "https://mukhanov.github.io/mlx-stack/"
BASE_PATH = "/mlx-stack/"

SITE_NAME = "MLX Stack"
TAGLINE = "Turn an Apple Silicon Mac into a local AI server."
GITHUB_URL = "https://github.com/mukhanov/mlx-stack"
REPO_RAW = GITHUB_URL + "/blob/main"
RELEASES_URL = GITHUB_URL + "/releases"
OG_IMAGE = BASE_PATH + "static/og.png"  # 1200x630 social card shipped from site/static/

# Google Search Console ownership of https://mukhanov.github.io/mlx-stack/ — keep it:
# removing the tag can revoke the verification.
GOOGLE_SITE_VERIFICATION = "MwGhJU3KNHudMzUnwM7XBNlnGJ0PKLBmh3VaFXjWwGM"

ROOT = Path(__file__).resolve().parent
PAGES_DIR = ROOT / "pages"
STATIC_DIR = ROOT / "static"
DOCS_DIR = ROOT.parent / "docs"
CONTENT_DIR = ROOT / "content"
OUT_DIR = ROOT / "_site"

SCREENSHOTS = ["monitor.png", "models.png", "studio.png", "tools.png", "dsh-provider.png"]
FOOTER_NOTE = (
    "MIT license. No telemetry from MLX Stack; this site loads nothing external "
    "and its only script is the memory calculator on the Memory page."
)

_FRONT_KEYS = ("title", "description", "nav", "order")

_CHANGELOG_RE = re.compile(r"^## (v\d+\.\d+\.\d+)", re.M)


# --- front matter ----------------------------------------------------------
def parse_page(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path.name}: missing '---' front matter block")
    end = text.index("\n---\n", 4)
    meta: dict = {"source": path, "slug": path.stem}
    for line in text[4:end].splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key not in _FRONT_KEYS:
            raise ValueError(f"{path.name}: unknown front-matter key {key!r}")
        meta[key] = value.strip()
    if not meta.get("title") or not meta.get("description"):
        raise ValueError(f"{path.name}: title and description are required")
    meta["body"] = text[end + 5:]
    return meta


def load_pages() -> list[dict]:
    pages = [parse_page(p) for p in sorted(PAGES_DIR.glob("*.html"))]
    pages += [parse_article(p) for p in sorted(CONTENT_DIR.glob("articles/*.md"))]
    for p in pages:
        if not p.get("nav"):  # pages hidden from nav (404) get no position
            p["nav"] = ""
            p["order"] = None
        else:
            p["order"] = int(p.get("order") or 500)
    pages.sort(key=lambda p: (p["order"] is None, p["order"] or 0))
    return pages


def parse_article(path: Path) -> dict:
    """An article in site/content/articles/: front matter, then Markdown."""
    meta = parse_page(path)
    meta["slug"] = "articles/" + path.stem
    meta["body"] = render_markdown(meta["body"])
    return meta


# --- URL helpers -----------------------------------------------------------
def page_path(slug: str) -> str:
    return BASE_PATH if slug == "index" else f"{BASE_PATH}{slug}.html"


def page_url(slug: str) -> str:
    return BASE_URL if slug == "index" else f"{BASE_URL}{slug}.html"


_LINK_RE = re.compile(r'(href|src)="/(?!/)')


def rewrite_links(fragment: str) -> str:
    """Rewrite site-root-relative /links to the configured BASE_PATH."""
    return _LINK_RE.sub(lambda m: f'{m.group(1)}="{BASE_PATH}', fragment)

# --- templates -------------------------------------------------------------
def esc(value: str) -> str:
    return html.escape(value, quote=True)


def layout(page: dict, nav: list[dict], prev: dict | None, nxt: dict | None) -> str:
    slug = page["slug"]
    title = esc(page["title"])
    canonical = page_url(slug)
    og_image_abs = BASE_URL + OG_IMAGE[len(BASE_PATH):]
    nav_html = "".join(
        f'<a href="{esc(page_path(p["slug"]))}"'
        + (' aria-current="page"' if p["slug"] == slug else "")
        + f">{esc(p['nav'])}</a>"
        for p in nav
    )
    pager = ""
    if prev or nxt:
        cells = []
        if prev:
            cells.append(
                f'<a class="pager-prev" href="{esc(page_path(prev["slug"]))}"'
                f' rel="prev">&#8592; {esc(prev["nav"])}</a>'
            )
        cells.append('<span class="pager-spacer"></span>')
        if nxt:
            cells.append(
                f'<a class="pager-next" href="{esc(page_path(nxt["slug"]))}"'
                f' rel="next">{esc(nxt["nav"])} &#8594;</a>'
            )
        pager = f'<nav class="pager" aria-label="Page navigation">{"".join(cells)}</nav>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{esc(page['description'])}">
<link rel="canonical" href="{canonical}">
<meta name="theme-color" content="#0c1210" media="(prefers-color-scheme: dark)">
<meta name="theme-color" content="#f7f9f7" media="(prefers-color-scheme: light)">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3' fill='%2320a35a'/%3E%3Crect x='4' y='4' width='8' height='8' rx='1' fill='%230c1210'/%3E%3C/svg%3E">
<meta property="og:site_name" content="{SITE_NAME}">
<meta property="og:type" content="website">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{esc(page['description'])}">
<meta property="og:url" content="{canonical}">
<meta property="og:image" content="{og_image_abs}">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="MLX Stack — a native macOS menu-bar app for local models">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{esc(page['description'])}">
<meta name="twitter:image" content="{og_image_abs}">
<link rel="stylesheet" href="{BASE_PATH}static/style.css">
<meta name="google-site-verification" content="{GOOGLE_SITE_VERIFICATION}">
</head>
<body>
<header class="site-header">
  <div class="wrap">
    <p class="brand"><a href="{BASE_PATH}">{SITE_NAME}</a> <span class="brand-sub">{esc(TAGLINE)}</span></p>
    <nav class="site-nav" aria-label="Site">{nav_html}</nav>
  </div>
</header>
<main class="wrap">
{rewrite_links(page['body']).strip()}
{pager}
</main>
<footer class="site-footer">
  <div class="wrap">
    <p><a href="{GITHUB_URL}">GitHub</a> &middot; <a href="{RELEASES_URL}">Releases</a> &middot; <a href="{REPO_RAW}/README.md">README</a> &middot; <a href="{REPO_RAW}/CHANGELOG.md">Changelog</a></p>
    <p class="fine">{esc(FOOTER_NOTE)}</p>
  </div>
</footer>
</body>
</html>
"""


def sitemap(pages: list[dict]) -> str:
    entries = []
    for p in pages:
        if p["slug"] == "404":
            continue
        mtime = datetime.fromtimestamp(p["source"].stat().st_mtime, timezone.utc)
        lastmod = mtime.strftime("%Y-%m-%d")
        entries.append(
            f"  <url><loc>{page_url(p['slug'])}</loc><lastmod>{lastmod}</lastmod></url>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(entries)
        + "\n</urlset>\n"
    )


def robots() -> str:
    # Note: on a github.io *project* site this file lands at /mlx-stack/robots.txt,
    # not the host root, so crawlers ignore it there; kept for a future custom domain.
    return (
        "User-agent: *\n"
        "Allow: /\n"
        f"\nSitemap: {BASE_URL}sitemap.xml\n"
    )


def latest_version() -> str:
    """The top '## vX.Y.Z' heading of CHANGELOG.md: the one place the version lives."""
    match = _CHANGELOG_RE.search((ROOT.parent / "CHANGELOG.md").read_text(encoding="utf-8"))
    if not match:
        raise SystemExit("no '## vX.Y.Z' heading in CHANGELOG.md")
    return match.group(1).lstrip("v")

BENCHMARKS_INDEX = ROOT.parent / "benchmarks" / "results" / "index.json"
_BENCH_LABELS = {
    "qwen4-35b-a3b-q4km": "Qwen4-35B-A3B (Q4_K_M)",
    "qwen3.8-27b-optiq4b": "Qwen3.8-27B dense (OptiQ 4-bit)",
    "qwen3.6-27b-optiq3.7": "Qwen3.6-27B dense (OptiQ ~3.7 bpw)",
    "gemma-4-12b-coder-8b": "gemma-4-12b-coder 8-bit",
    "qwen3-0.6b-4b": "Qwen3-0.6B (4-bit)",
}


def _rounded(value: float, places: int) -> str:
    """Half-up rounding, the way the README table rounds (21.65 -> 21.7)."""
    return f"{Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP):f}"


def benchmarks_table() -> str:
    """The throughput table, read from benchmarks/results/index.json at build
    time so the page cannot drift from the published results."""
    if not BENCHMARKS_INDEX.is_file():
        raise SystemExit(f"benchmarks index missing: {BENCHMARKS_INDEX}")
    index = json.loads(BENCHMARKS_INDEX.read_text(encoding="utf-8"))
    order = list(_BENCH_LABELS)
    rows = sorted((r for r in index["rows"] if r.get("status") == "ok"),
                  key=lambda r: (order.index(r["slug"]) if r["slug"] in order else len(order),
                                 r["slug"], r["ctx"]))
    head = ("Model", "Backend", "Context", "TTFT short s", "TTFT long s",
            "Prefill tok/s", "Decode tok/s", "Peak RSS GiB", "Swap Δ GiB")

    def row(cells, header=False):
        tag = "th" if header else "td"
        return "<tr>" + "".join(
            f"<{tag}>{c}</{tag}>" if i < 3 or header else f'<td class="m">{c}</td>'
            for i, c in enumerate(cells)) + "</tr>"

    out = ["<table>",
           f"<caption>Runs of {esc(index['generated'][:10])}, temperature 0</caption>",
           "<thead>" + row(head, header=True) + "</thead>",
           "<tbody>"]
    for r in rows:
        cells = [esc(_BENCH_LABELS.get(r["slug"], r["model"])),
                 "llama.cpp" if r["backend"] == "gguf" else "MLX", f"{r['ctx'] // 1024}K"]
        for key, places in (("ttft_short_s", 2), ("ttft_long_s", 2),
                            ("prefill_tok_s", 1), ("decode_tok_s", 1),
                            ("peak_rss_gib", 1), ("swap_delta_gib", 1)):
            value = r.get(key)
            if key == "swap_delta_gib" and value is not None and abs(value) < 0.05:
                value = 0.0            # sampler noise, not a change in swap
            cells.append("—" if value is None else _rounded(value, places))
        out.append(row(cells))
    out += ["</tbody>", "</table>"]
    return "\n".join(out)

# --- build -----------------------------------------------------------------
def main() -> None:
    pages = load_pages()
    nav = [p for p in pages if p["nav"]]
    substitutions = {"{{VERSION}}": latest_version(), "{{BENCHMARKS_TABLE}}": benchmarks_table}
    for page in pages:
        for marker, value in substitutions.items():
            if marker in page["body"]:
                page["body"] = page["body"].replace(marker, value() if callable(value) else value)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "img").mkdir(parents=True)
    (OUT_DIR / "static").mkdir(parents=True)
    for page in pages:
        prev = nxt = None
        if page["nav"]:
            i = nav.index(page)
            prev = nav[i - 1] if i > 0 else None
            nxt = nav[i + 1] if i + 1 < len(nav) else None
        out = OUT_DIR / f"{page['slug']}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(layout(page, nav, prev, nxt), encoding="utf-8")

    for name in SCREENSHOTS:
        src = DOCS_DIR / name
        if not src.is_file():
            raise SystemExit(f"screenshot missing: {src}")
        shutil.copy2(src, OUT_DIR / "img" / name)

    for item in STATIC_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, OUT_DIR / "static" / item.name)

    (OUT_DIR / "sitemap.xml").write_text(sitemap(pages), encoding="utf-8")
    (OUT_DIR / "robots.txt").write_text(robots(), encoding="utf-8")

    print(f"built {len(pages)} pages into {OUT_DIR} (base path {BASE_PATH})")


if __name__ == "__main__":
    main()
