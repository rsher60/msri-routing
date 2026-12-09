"""Identical text normalization for cheap and reference outputs."""
import re
import unicodedata

_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}.*$", re.MULTILINE)
_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
_MD_CHARS = re.compile(r"[#|*_`]")
_LONE_SEP = re.compile(r"(?<!\d)[.,]|[.,](?!\d)")  # keep , . only between digits
_OTHER_PUNCT = re.compile(r"[^\w\s.,]|_")


def normalize_tokens(text: str, is_markdown: bool = False) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "").lower()
    if is_markdown:
        text = _TABLE_SEP.sub(" ", text)
        text = _LIST_MARKER.sub(" ", text)
        text = _MD_CHARS.sub(" ", text)
    text = _OTHER_PUNCT.sub(" ", text)
    text = _LONE_SEP.sub(" ", text)
    return text.split()
