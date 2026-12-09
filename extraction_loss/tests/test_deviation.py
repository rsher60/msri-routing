"""Disclosed post-hoc sensitivity analysis for reference-markdown artifacts (review finding)."""
from extraction_loss.deviation import clean_docling_markdown, collapse_repeated_cells
from extraction_loss.loss import doc_losses, table_row_loss


def test_html_entities_unescaped():
    assert clean_docling_markdown("R&amp;D spend &lt; 5%") == "R&D spend < 5%"


def test_comment_placeholders_removed():
    md = "Intro\n\n<!-- image -->\n\nText <!-- formula-not-decoded --> more"
    out = clean_docling_markdown(md)
    assert "image" not in out and "formula" not in out
    assert "Intro" in out and "more" in out


def test_link_urls_dropped_keeping_text():
    assert clean_docling_markdown("see [the docs](https://x.org/a)") == "see the docs"


def test_cleaning_removes_spurious_loss():
    cheap = "Our R&D budget grew strongly in the year to ten million"
    ref = "Our R&amp;D budget grew strongly\n\n<!-- image -->\n\nin the year to ten million"
    assert doc_losses(ref, cheap)["sequence_loss"] > 0
    assert doc_losses(clean_docling_markdown(ref), cheap)["sequence_loss"] == 0


def test_repeated_neighbour_cells_collapsed():
    assert collapse_repeated_cells(["Revenue", "Revenue", "100", "100", "Revenue"]) == ["Revenue", "100", "Revenue"]


def test_collapsing_recovers_merged_cell_row():
    row = ["Revenue", "Revenue", "100"]
    assert table_row_loss([row], ["Revenue 100"]) == 1.0
    assert table_row_loss([collapse_repeated_cells(row)], ["Revenue 100"]) == 0.0
