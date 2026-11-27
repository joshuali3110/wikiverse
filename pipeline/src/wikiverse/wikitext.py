"""Extract deliberately-written article links from raw wikitext.

We work on *unexpanded* wikitext on purpose: navboxes, sidebars, flag icons and
other templates appear as ``{{Name|...}}`` and are therefore not counted, while
links typed into the article (prose, infobox parameters, lists, See also) are.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterator
from urllib.parse import unquote

# Content inside these tags is not article prose (citations, code, math, ...).
_STRIP_TAGS = "nowiki|ref|math|chem|ce|pre|syntaxhighlight|source|score|timeline|code|graph|mapframe|templatedata"
_STRIP_RE = re.compile(
    r"<!--.*?(?:-->|\Z)"  # comments (unclosed runs to end, like MediaWiki)
    rf"|<(?:{_STRIP_TAGS})\b[^>]*/>"  # self-closing, e.g. <ref name="a" />
    rf"|<({_STRIP_TAGS})\b[^>]*>.*?</\1\s*>",  # paired
    re.S | re.I,
)

# Innermost [[target]] or [[target|label]]. Nested links (e.g. inside a File
# caption) are still found because the outer link fails to match.
_LINK_RE = re.compile(r"\[\[([^\[\]{}|<>\n]+)(?:\|[^\[\]]*)?\]\]")

# Hatnotes whose parameters are article links, e.g. {{Main|Photosynthesis}}.
_HATNOTE_RE = re.compile(
    r"\{\{\s*(?:main|main article|see also|seealso|further|further information|details)\s*\|([^{}]*)\}\}",
    re.I,
)

_HEADING_RE = re.compile(r"^==", re.M)
_INVALID_TITLE_CHARS = set("[]{}|<>")

# Namespace aliases that siteinfo doesn't list but MediaWiki accepts everywhere.
NAMESPACE_ALIASES = {"image": 6, "image talk": 7, "project": 4, "project talk": 5}


class TitleNormalizer:
    """Map a raw link target to a canonical main-namespace title, or None."""

    def __init__(self, namespaces: dict[str, int]):
        self.namespaces = {**NAMESPACE_ALIASES, **{k.lower(): v for k, v in namespaces.items()}}

    def __call__(self, raw: str) -> str | None:
        t = raw
        if "&" in t:
            t = html.unescape(t)
        if "%" in t:
            t = unquote(t)
        t = t.split("#", 1)[0].replace("_", " ")
        t = " ".join(t.split())
        if t.startswith(":"):
            t = t[1:].lstrip()
        if not t:
            return None  # pure section link like [[#History]]
        if ":" in t:
            prefix = " ".join(t.split(":", 1)[0].split()).lower()
            ns = self.namespaces.get(prefix)
            if ns is not None and ns != 0:
                return None  # File:, Category:, Template:, ...
        if not _INVALID_TITLE_CHARS.isdisjoint(t):
            return None
        return t[0].upper() + t[1:]


def extract_links(text: str, normalize: TitleNormalizer) -> Iterator[tuple[str, int, bool]]:
    """Yield (target_title, ordinal, in_lead) for each distinct link, in document order."""
    text = _STRIP_RE.sub(" ", text)
    heading = _HEADING_RE.search(text)
    lead_end = heading.start() if heading else len(text)

    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _LINK_RE.finditer(text)]
    for m in _HATNOTE_RE.finditer(text):
        for param in m.group(1).split("|"):
            if "=" not in param:
                found.append((m.start(), param))
    found.sort(key=lambda p: p[0])

    seen: set[str] = set()
    ordinal = 0
    for pos, raw in found:
        title = normalize(raw)
        if title is None or title in seen:
            continue
        seen.add(title)
        yield title, ordinal, pos < lead_end
        ordinal += 1
