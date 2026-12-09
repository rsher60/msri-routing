from pathlib import Path

import pymupdf as fitz
import pytest

from extraction_loss.config import load_config
from extraction_loss.extract import cheap_extract, reference_extract
from extraction_loss.goldset import load_eval_set

R = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def small_pdf() -> Path:
    pdfs = [d["path"] for d in load_eval_set(R) if d["path"].suffix.lower() == ".pdf"]
    return min(pdfs, key=lambda p: p.stat().st_size)


def _n_pages(p: Path) -> int:
    with fitz.open(p) as doc:
        return doc.page_count


def test_cheap_extract_one_string_per_page(small_pdf):
    out = cheap_extract(small_pdf)
    assert len(out["pages"]) == _n_pages(small_pdf)
    assert all(isinstance(t, str) for t in out["pages"])


@pytest.fixture(scope="module")
def ref_out(small_pdf):
    return reference_extract(small_pdf, load_config())


def test_reference_extract_pages_and_provenance(small_pdf, ref_out):
    assert "error" not in ref_out
    assert [p["page_no"] for p in ref_out["pages"]] == list(range(1, _n_pages(small_pdf) + 1))
    assert ref_out["options"]["do_ocr"] is True and ref_out["docling_version"]
    assert any(p["markdown"].strip() for p in ref_out["pages"])


def test_reference_extract_missing_file_returns_error():
    out = reference_extract(Path("/nonexistent/x.pdf"), load_config())
    assert "error" in out and "elapsed_s" in out
