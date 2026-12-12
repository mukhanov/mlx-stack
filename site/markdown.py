"""A small Markdown renderer for the site's articles (standard library only).

It covers what the articles use: ATX headings, paragraphs, fenced code blocks,
blockquotes, flat and one-level-nested lists, pipe tables, links, images, bold,
italics, inline code and bare URLs. It is not a general Markdown implementation;
unknown constructs come out as escaped text, never as raw HTML.
"""

from __future__ import annotations

import html
import re

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^```\s*(\w+)?\s*$")
_LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_BARE_URL = re.compile(r"(?<![\w\"'=(\[])(https?://[^\s<>]+)")

_PLACEHOLDER = "\x00{}\x00"
_TRAILING = ".,;:!?)>"


def slugify(text: str) -> str:
    """Anchor id for a heading: lowercase, punctuation dropped, spaces to dashes."""
    text = re.sub(r"[`*_~]", "", text).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _link_url(m) -> str:
    url = m[1].rstrip(_TRAILING)
    tail = m[1][len(url):]
    return f'<a href="{url}">{url}</a>{tail}'


def inline(text: str) -> str:
    """Inline formatting, with inline code protected from every other rule."""
    codes = []

    def keep_code(m):
        codes.append(m[1])
        return _PLACEHOLDER.format(len(codes) - 1)

    text = re.sub(r"`([^`\n]+)`", keep_code, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)",
                  r'<img src="\2" alt="\1" loading="lazy">', text)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)",
                  r'<a href="\2">\1</a>', text)
    # bare URLs become links, but never inside a tag produced above
    parts = re.split(r"(<[^>]+>)", text)
    text = "".join(part if part.startswith("<") else _BARE_URL.sub(_link_url, part)
                   for part in parts)
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"<em>\1</em>", text)
    for i, code in enumerate(codes):
        text = text.replace(_PLACEHOLDER.format(i), f"<code>{html.escape(code)}</code>")
    return text


def _table_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _render_list(items, ordered: bool) -> str:
    """items: (indent, text); one level of nesting inside a top-level item."""
    tag = "ol" if ordered else "ul"
    out = [f"<{tag}>"]
    open_li = nested = False
    for indent, text in items:
        if indent == 0:
            if nested:
                out.append(f"</{tag}>")
                nested = False
            if open_li:
                out.append("</li>")
            out.append("<li>" + inline(text))
            open_li = True
        else:
            if not nested:
                out.append(f"<{tag}>")   # inside the still-open parent <li>
                nested = True
            out.append("<li>" + inline(text) + "</li>")
    if nested:
        out.append(f"</{tag}>")
    if open_li:
        out.append("</li>")
    out.append(f"</{tag}>")
    return "".join(out)


def render(text: str) -> str:
    """Markdown text -> an HTML fragment."""
    lines = text.replace("\r\n", "\n").split("\n")
    out, paragraph = [], []
    i = 0

    def flush_paragraph():
        if paragraph:
            out.append("<p>" + inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    while i < len(lines):
        line = lines[i]

        if m := _FENCE.match(line):
            flush_paragraph()
            lang = m[1] or ""
            body = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1
            cls = f' class="language-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>" + html.escape("\n".join(body)) + "</code></pre>")
            continue

        if not line.strip():
            flush_paragraph()
            i += 1
            continue

        if m := _HEADING.match(line):
            flush_paragraph()
            depth, heading = len(m[1]), m[2]
            out.append(f'<h{depth} id="{slugify(heading)}">{inline(heading)}</h{depth}>')
            i += 1
            continue

        if line.lstrip().startswith(">"):
            flush_paragraph()
            quoted = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                quoted.append(lines[i].lstrip()[1:].lstrip())
                i += 1
            out.append("<blockquote><p>" + inline(" ".join(quoted)) + "</p></blockquote>")
            continue

        if "|" in line and i + 1 < len(lines) and _TABLE_RULE.match(lines[i + 1] or ""):
            flush_paragraph()
            header = _table_cells(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                rows.append(_table_cells(lines[i]))
                i += 1
            head = "<tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr>"
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>"
                           for row in rows)
            out.append(f"<table><thead>{head}</thead><tbody>{body}</tbody></table>")
            continue

        if m := _LIST_ITEM.match(line):
            flush_paragraph()
            items, ordered = [], False
            while i < len(lines) and lines[i].strip():
                m = _LIST_ITEM.match(lines[i])
                if m:
                    ordered = ordered or m[2][0].isdigit()
                    items.append((len(m[1]), m[3]))
                    i += 1
                    continue
                if items and items[-1][0] >= 2 and not _LIST_ITEM.match(lines[i]):
                    indent, text = items[-1]     # the nested item's continuation line
                    items[-1] = (indent, text + " " + lines[i].strip())
                    i += 1
                    continue
                break
            out.append(_render_list(items, ordered))
            continue

        paragraph.append(line.strip())
        i += 1

    flush_paragraph()
    return "\n".join(out) + "\n"
