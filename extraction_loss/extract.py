"""Cheap (pdfplumber) and reference (Docling) extraction, cached per document.

CLI: python -m extraction_loss.extract {cheap|reference} [--only NORM]
Skips documents already cached, so an interrupted run resumes.
"""
import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import pymupdf as fitz
import pdfplumber

from extraction_loss.config import load_config
from extraction_loss.goldset import load_eval_set

RESEARCH_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(__file__).with_name("cache")


def cheap_extract(pdf: Path) -> dict:
    with pdfplumber.open(pdf) as doc:
        return {"pages": [p.extract_text() or "" for p in doc.pages]}


def _converter(cfg: dict):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    d = cfg["docling"]
    opts = PdfPipelineOptions(do_ocr=d["do_ocr"], do_table_structure=d["do_table_structure"],
                              document_timeout=d["document_timeout_s"])
    opts.table_structure_options.mode = (TableFormerMode.ACCURATE if d["table_mode"] == "accurate"
                                         else TableFormerMode.FAST)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    resolved = {"do_ocr": opts.do_ocr, "do_table_structure": opts.do_table_structure,
                "document_timeout": opts.document_timeout,
                "table_mode": opts.table_structure_options.mode.value,
                "ocr_options": repr(opts.ocr_options)}
    return conv, resolved


_CONV_CACHE: dict = {}


def reference_extract(pdf: Path, cfg: dict) -> dict:
    t0 = time.time()
    try:
        from docling.datamodel.base_models import ConversionStatus

        key = json.dumps(cfg["docling"], sort_keys=True)
        if key not in _CONV_CACHE:
            _CONV_CACHE[key] = _converter(cfg)
        conv, resolved = _CONV_CACHE[key]
        res = conv.convert(pdf, raises_on_error=False)
        if res.status != ConversionStatus.SUCCESS:
            return {"error": f"docling status {res.status.value}: {res.errors}",
                    "elapsed_s": time.time() - t0}
        doc = res.document
        with fitz.open(pdf) as f:
            n_pages = f.page_count
        tables: dict[int, list] = {}
        for t in doc.tables:
            if not t.prov:
                continue
            grid = [[cell.text for cell in row] for row in t.data.grid]
            tables.setdefault(t.prov[0].page_no, []).append(grid)
        pages = [{"page_no": p, "markdown": doc.export_to_markdown(page_no=p),
                  "tables": tables.get(p, [])} for p in range(1, n_pages + 1)]
        return {"pages": pages, "docling_version": importlib.metadata.version("docling"),
                "options": resolved, "elapsed_s": time.time() - t0}
    except Exception as e:  # recorded and reported, never silently dropped
        return {"error": f"{type(e).__name__}: {e}", "elapsed_s": time.time() - t0}


def load_cached(kind: str, norm: str) -> dict | None:
    p = CACHE_DIR / kind / f"{norm}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cheap", "reference"])
    ap.add_argument("--only")
    a = ap.parse_args()
    cfg = load_config()
    out_dir = CACHE_DIR / a.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = [d for d in load_eval_set(RESEARCH_DIR) if not a.only or d["norm"] == a.only]
    n_err = 0
    for i, d in enumerate(docs, 1):
        target = out_dir / f"{d['norm']}.json"
        if target.exists():
            continue
        out = cheap_extract(d["path"]) if a.kind == "cheap" else reference_extract(d["path"], cfg)
        target.write_text(json.dumps(out))
        n_err += "error" in out
        print(f"[{i}/{len(docs)}] {d['file']} {'ERROR ' + out['error'][:80] if 'error' in out else 'ok'}"
              f" {out.get('elapsed_s', 0):.1f}s", flush=True)
    total_err = sum("error" in json.loads(p.read_text()) for p in out_dir.glob("*.json"))
    print(f"done: {len(list(out_dir.glob('*.json')))} cached, {total_err} errors")


if __name__ == "__main__":
    main()
