"""Per-document extraction-loss metrics (reference vs. cheap output)."""
from collections import Counter

from extraction_loss.normalize import normalize_tokens


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def ngram_recall(ref: list[str], hyp: list[str], n: int) -> float | None:
    """Multiset recall of reference n-grams in hyp; None if ref has < n tokens."""
    if len(ref) < n:
        return None
    r, h = _ngrams(ref, n), _ngrams(hyp, n)
    return sum(min(c, h[g]) for g, c in r.items()) / sum(r.values())


def doc_losses(ref_text: str, cheap_text: str, n: int = 4) -> dict:
    ref = normalize_tokens(ref_text, is_markdown=True)
    hyp = normalize_tokens(cheap_text)
    seq, uni = ngram_recall(ref, hyp, n), ngram_recall(ref, hyp, 1)
    sequence_loss = None if seq is None else 1 - seq
    text_loss = None if uni is None else 1 - uni
    order_loss = None if seq is None else sequence_loss - text_loss
    return {"sequence_loss": sequence_loss, "text_loss": text_loss,
            "order_loss": order_loss, "ref_tokens": len(ref)}


def _is_subsequence(needle: list[str], hay: list[str]) -> bool:
    it = iter(hay)
    return all(tok in it for tok in needle)


def table_row_loss(ref_rows: list[list[str]], cheap_lines: list[str],
                   min_cells: int = 2) -> float | None:
    """Fraction of reference rows (>= min_cells non-empty cells) that no single
    cheap line contains, cell tokens in order. None if no qualifying rows."""
    lines = [normalize_tokens(l) for l in cheap_lines]
    rows = []
    for row in ref_rows:
        cells = [normalize_tokens(c) for c in row]
        cells = [c for c in cells if c]
        if len(cells) >= min_cells:
            rows.append([t for c in cells for t in c])
    if not rows:
        return None
    lost = sum(not any(_is_subsequence(r, l) for l in lines) for r in rows)
    return lost / len(rows)
