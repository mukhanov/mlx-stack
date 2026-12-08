#!/usr/bin/env python3
"""Check the built site: every internal link and image reference in
site/_site must resolve to a file, every anchor (in-page and cross-page)
must exist, and every page must carry title, description and a canonical URL.

Usage: python3 site/check_links.py   (run after python3 site/build.py)
Exit code 1 on any failure.
"""
from __future__ import annotations

import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import BASE_PATH, BASE_URL  # noqa: E402

OUT = Path(__file__).resolve().parent / "_site"
SKIP_SCHEMES = ("http://", "https://", "mailto:", "data:")


class PageChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.refs: list[tuple[str, str]] = []  # (kind, value)
        self.ids: set[str] = set()
        self.title = ""
        self.description = ""
        self.canonical = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("href"):
            self.refs.append(("href", a["href"]))
        if a.get("src"):
            self.refs.append(("src", a["src"]))
        if tag == "title":
            self._in_title = True
        if tag == "meta" and a.get("name") == "description":
            self.description = a.get("content", "")
        if tag == "link" and a.get("rel") == "canonical":
            self.canonical = a.get("href", "")
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "a" and a.get("name"):
            self.ids.add(a["name"])

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data


_ANCHORS: dict[Path, set[str]] = {}


def parse(page: Path) -> PageChecker:
    parser = PageChecker()
    parser.feed(page.read_text(encoding="utf-8"))
    _ANCHORS[page] = parser.ids
    return parser


def anchor_exists(page: Path, fragment: str) -> bool:
    if page not in _ANCHORS:
        parse(page)
    return fragment in _ANCHORS[page]


def check() -> int:
    problems: list[str] = []
    files = sorted(OUT.rglob("*.html"))
    if not files:
        print("no HTML files under", OUT)
        return 1

    for path in files:
        rel = path.relative_to(OUT)
        parser = parse(path)

        if not parser.title.strip():
            problems.append(f"{rel}: missing <title>")
        if not parser.description.strip():
            problems.append(f"{rel}: missing meta description")
        if not parser.canonical.startswith(BASE_URL):
            problems.append(f"{rel}: missing/incorrect canonical ({parser.canonical!r})")

        for kind, value in parser.refs:
            if value.startswith(SKIP_SCHEMES):
                continue
            if value.startswith("#"):
                fragment = unquote(urlparse(value).fragment)
                if fragment and fragment not in parser.ids:
                    problems.append(f"{rel}: in-page anchor #{fragment} has no id")
                continue
            url = urlparse(value)
            if not url.path:
                if url.fragment and url.fragment not in parser.ids:
                    problems.append(f"{rel}: anchor #{url.fragment} has no id")
                continue
            p = unquote(url.path)
            if p.startswith(BASE_PATH):
                resolved = OUT / p[len(BASE_PATH):]
            elif p.startswith("/"):
                problems.append(f"{rel}: {kind}={value!r} is root-relative outside {BASE_PATH}")
                continue
            else:
                resolved = (path.parent / p).resolve()
            if not resolved.exists():
                problems.append(f"{rel}: {kind}={value!r} does not resolve")
            elif url.fragment and resolved.suffix == ".html":
                if not anchor_exists(resolved, url.fragment):
                    problems.append(
                        f"{rel}: {kind}={value!r} fragment #{url.fragment} not found"
                    )

    xml = OUT / "sitemap.xml"
    if not xml.is_file():
        problems.append("sitemap.xml missing")
    else:
        text = xml.read_text(encoding="utf-8")
        for page in files:
            slug = page.relative_to(OUT).as_posix()
            if slug == "404.html":
                continue
            expected = BASE_URL if slug == "index.html" else BASE_URL + slug
            if expected not in text:
                problems.append(f"sitemap.xml: {expected} missing")

    print(f"checked {len(files)} pages, {len(problems)} problem(s)")
    for p in problems:
        print("FAIL:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(check())
