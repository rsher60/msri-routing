import pytest

from extraction_loss.normalize import normalize_tokens
from extraction_loss.loss import ngram_recall, doc_losses, table_row_loss


def test_normalize_keeps_numbers_whole():
    assert normalize_tokens("Revenue: $1,234.5 (USD)") == ["revenue", "1,234.5", "usd"]


def test_normalize_strips_markdown():
    md = "## Title\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert normalize_tokens(md, is_markdown=True) == ["title", "a", "b", "1", "2"]


def test_recall_identical_is_one():
    t = "the quick brown fox jumps".split()
    assert ngram_recall(t, t, 4) == 1.0


def test_recall_is_multiset_and_ignores_extra_hyp():
    ref = "a b c d a b c d".split()
    hyp = "x a b c d y".split()
    # ref 4-grams: abcd, bcda, cdab, dabc, abcd (5); hyp has abcd once -> 1/5
    assert ngram_recall(ref, hyp, 4) == pytest.approx(1 / 5)


def test_recall_short_reference_is_none():
    assert ngram_recall(["a", "b", "c"], ["a", "b", "c"], 4) is None
    assert doc_losses("", "anything")["sequence_loss"] is None


def test_order_loss_detects_scramble():
    d = doc_losses("one two three four five six", "four five six one two three")
    assert d["text_loss"] == 0.0
    assert d["sequence_loss"] > 0
    assert d["order_loss"] == d["sequence_loss"]


def test_table_row_loss():
    rows = [["Revenue", "100", "200"], ["Cost", "50", "60"], ["only-one-cell", "", ""]]
    lines = ["Revenue 100 200", "Cost", "50 60"]
    assert table_row_loss(rows, lines) == 0.5  # row 3 ignored (<2 non-empty cells)
    assert table_row_loss([], lines) is None
