import io
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime
timestamp = datetime.now().strftime("%Y-%m-%d")
import pdfplumber

try:
    from PIL import Image as _PILImage
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

_PAGE_TIMEOUT_SECONDS = 120   # max seconds to wait for a single page worker
_LARGE_FILE_WARN_MB   = 200   # log a warning for files above this size
_IMAGE_EXTENSIONS     = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def _image_to_pdf_bytes(image_path):
    """Convert an image file (or multi-frame TIFF/GIF) to PDF bytes in memory.

    Each frame becomes one PDF page, so a multi-page TIFF produces a
    multi-page PDF and gets a proper length multiplier rather than always
    scoring as a single-page document.
    """
    if not _PIL_AVAILABLE:
        raise RuntimeError(
            "Pillow is not installed. Run: pip install Pillow"
        )

    img = _PILImage.open(image_path)

    # Collect all frames (handles animated GIF, multi-page TIFF, etc.)
    frames = []
    try:
        while True:
            frames.append(img.copy().convert("RGB"))
            img.seek(img.tell() + 1)
    except (EOFError, AttributeError):
        pass

    if not frames:
        frames = [img.convert("RGB")]

    buf = io.BytesIO()
    if len(frames) == 1:
        frames[0].save(buf, format="PDF")
    else:
        frames[0].save(buf, format="PDF", save_all=True, append_images=frames[1:])

    return buf.getvalue()


def _page_factors(word_count, visual_count, table_count, box_count,
                  t_max, v_max, b_max):
    """Return the three normalised factor scores and the layout multiplier."""
    phi_t = 1.0 if word_count >= t_max else math.log(word_count + 1) / math.log(t_max + 1)
    psi_v = min(1.0, visual_count / v_max)
    tau_b = min(1.0, table_count / b_max)
    layout_mult = 1.0 + math.log(1.0 + float(box_count))
    return phi_t, psi_v, tau_b, layout_mult


def calculate_page_msri(word_count, visual_count, table_count, box_count,
                        t_max=800, v_max=5, b_max=3,
                        w_t=0.20, w_v=0.51, w_b=0.30):
    phi_t, psi_v, tau_b, layout_mult = _page_factors(
        word_count, visual_count, table_count, box_count, t_max, v_max, b_max
    )
    base_density = (w_t * phi_t) + (w_v * psi_v) + (w_b * tau_b)
    return float(base_density * layout_mult)


def _process_page_bytes(pdf_bytes, page_idx, t_max, v_max, b_max, w_t, w_v, w_b,
                        min_image_area_ratio=0.01):
    """Worker: runs in a separate process to bypass the GIL.

    Each sub-operation is individually guarded so a single bad page element
    (e.g. a corrupt image object, a hanging table detector) cannot crash the
    whole page — it degrades gracefully to zero for that element.

    Returns:
        (page_score, words, visuals, tables, boxes,
         is_scanned, text_contrib, visual_contrib, table_contrib, layout_mult)
    """
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page = pdf.pages[page_idx]

        # --- Text ---
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        word_count = len(text.split())

        # --- Visuals (filter vector primitives by minimum area) ---
        try:
            page_area = (page.width or 1) * (page.height or 1)
            min_area  = page_area * min_image_area_ratio
            visual_count = sum(
                1 for img in page.images
                if (img["x1"] - img["x0"]) * (img["y1"] - img["y0"]) >= min_area
            )
        except Exception:
            visual_count = 0

        # --- Tables (line-based primary, text-alignment fallback) ---
        try:
            detected_tables = page.find_tables() or []
        except Exception:
            detected_tables = []

        if not detected_tables and word_count > 50:
            try:
                detected_tables = page.find_tables(table_settings={
                    "vertical_strategy":   "text",
                    "horizontal_strategy": "text",
                    "snap_tolerance": 3,
                    "join_tolerance":  3,
                    "min_words_vertical":   3,
                    "min_words_horizontal": 1,
                }) or []
            except Exception:
                pass
        table_count = len(detected_tables)

        # --- Layout fragmentation ---
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        box_count  = len(paragraphs) + table_count + visual_count

        # --- Scanned-page detection (tracked only; decision made at the
        #     DOCUMENT level in get_pdf_msri, not here per-page) ---
        try:
            has_rects    = len(page.rects) > 0
            has_drawings = len(getattr(page, 'drawings', [])) > 0
        except Exception:
            has_rects = has_drawings = False

        is_scanned = word_count < 5 and (visual_count > 0 or has_rects or has_drawings)

        # NOTE: no per-page ceiling/boost here. Applying it per-page used to let
        # a single stray low-text page (a cover slide, a lone photo) silently
        # inflate a whole multi-page document's average score even when the
        # document itself was normal, machine-readable text -- confirmed on
        # real documents where humans scored 2-4 but the contaminated formula
        # scored 13-14. See research_explanantion.md SS7.6/7.7. Real pages are
        # always scored on their own raw features; the scanned/OCR-need
        # judgment is applied once, document-wide, below.
        phi_t, psi_v, tau_b, layout_mult = _page_factors(
            word_count, visual_count, table_count, box_count, t_max, v_max, b_max
        )

        text_contrib   = w_t * phi_t * layout_mult
        visual_contrib = w_v * psi_v * layout_mult
        table_contrib  = w_b * tau_b * layout_mult
        page_score     = text_contrib + visual_contrib + table_contrib

        return (
            page_score,
            word_count, visual_count, table_count, box_count,
            is_scanned,
            text_contrib, visual_contrib, table_contrib,
            layout_mult,
        )


SCANNED_DOMINANT_FRACTION = 0.5   # >50% of pages scanned -> whole doc is "scanned" (matches annotation_guide.md)
SCANNED_OVERRIDE = 6.5            # raw overall_msri assigned to dominant-scanned docs; see research_explanantion.md SS7.7
                                   # for how this was chosen (empirically above the gold-class-4 boundary, ~5.3, with
                                   # margin below typical gold-class-5 scores, ~8+). Escalating to class 5 would need a
                                   # real vision-model read of the scan and is out of scope -- future work, not faked here.


def get_pdf_msri(file_path, t_max=800, v_max=5, b_max=3, w_t=0.20, w_v=0.51, w_b=0.30,
                  length_weight=1.5, min_image_area_ratio=0.01, _pdf_bytes=None,
                  scanned_override=SCANNED_OVERRIDE, scanned_dominant_fraction=SCANNED_DOMINANT_FRACTION):
    """Parallel MSRI computation with per-factor contribution tracking.

    length_weight       : scales log(N) in the document-length multiplier.
    min_image_area_ratio: minimum page-area fraction an image must occupy to
                          be counted (filters pdfplumber vector primitives).
    _pdf_bytes          : pre-converted PDF bytes (used when the source file is
                          an image that has already been converted by the caller).
    scanned_override    : raw overall_msri assigned when scanned_dominant_fraction
                          of pages are flagged scanned (an OCR step will be
                          needed regardless of apparent density -- pdfplumber
                          cannot assess structure inside a raster scan).
    scanned_dominant_fraction: fraction of pages that must be flagged scanned for
                          the document-level override to apply (mirrors the
                          annotation guide's "score based on dominant portion" rule).

    Raises RuntimeError with a descriptive message for unrecoverable failures
    (file not found, password-protected, fully corrupted). Individual page
    failures are tolerated: the page is skipped and counted in pages_failed.
    """
    payload = {
        "file": os.path.basename(file_path),
        "overall_msri": 0.0,
        "total_pages": 0,
        "pages_processed": 0,
        "pages_failed": 0,
        "contains_scanned_pages": False,
        "scanned_page_fraction": 0.0,
        "dominant_scanned": False,
        "factor_contributions": {"text": 0.0, "visuals": 0.0, "tables": 0.0},
        "avg_layout_multiplier": 0.0,
        "length_multiplier": 0.0,
        "aggregated_metrics": {
            "total_words": 0, "total_visuals": 0,
            "total_tables": 0, "total_boxes": 0,
        },
    }

    # --- File-level guards ---
    if not os.path.exists(file_path):
        raise RuntimeError(f"File not found: {file_path}")

    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb > _LARGE_FILE_WARN_MB:
        payload["warning"] = f"Large file ({file_size_mb:.1f} MB) — processing may be slow"
        print(f"    [warning] {payload['warning']}", flush=True)

    # Use pre-converted bytes (image path) or read the PDF from disk
    if _pdf_bytes is not None:
        pdf_bytes = _pdf_bytes
    else:
        try:
            with open(file_path, "rb") as f:
                pdf_bytes = f.read()
        except OSError as e:
            raise RuntimeError(f"Cannot read file: {e}") from e

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            N = len(pdf.pages)
    except Exception as e:
        raise RuntimeError(
            f"Cannot open PDF (password-protected or corrupted): {e}"
        ) from e

    payload["total_pages"] = N
    if N == 0:
        payload["warning"] = "PDF has 0 pages"
        return payload

    # --- Page-level processing with per-page fault tolerance ---
    total_score = 0.0
    text_sum = visual_sum = table_sum = layout_sum = 0.0
    pages_failed = 0
    scanned_pages = 0

    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(_process_page_bytes, pdf_bytes, idx,
                            t_max, v_max, b_max, w_t, w_v, w_b,
                            min_image_area_ratio)
            for idx in range(N)
        ]

        for page_idx, future in enumerate(futures):
            try:
                (page_score,
                 words, visuals, tables, boxes,
                 is_scanned,
                 tc, vc, tbc, lm) = future.result(timeout=_PAGE_TIMEOUT_SECONDS)

                total_score  += page_score
                text_sum     += tc
                visual_sum   += vc
                table_sum    += tbc
                layout_sum   += lm

                payload["aggregated_metrics"]["total_words"]   += words
                payload["aggregated_metrics"]["total_visuals"] += visuals
                payload["aggregated_metrics"]["total_tables"]  += tables
                payload["aggregated_metrics"]["total_boxes"]   += boxes
                if is_scanned:
                    payload["contains_scanned_pages"] = True
                    scanned_pages += 1

            except FuturesTimeoutError:
                pages_failed += 1
                print(f"    [page {page_idx + 1} timed out after {_PAGE_TIMEOUT_SECONDS}s — skipped]",
                      flush=True)
            except Exception as e:
                pages_failed += 1
                print(f"    [page {page_idx + 1} failed: {type(e).__name__}: {e} — skipped]",
                      flush=True)

    pages_ok = N - pages_failed
    payload["pages_processed"] = pages_ok
    payload["pages_failed"]    = pages_failed

    if pages_failed > 0:
        payload["warning"] = f"{pages_failed}/{N} pages skipped due to errors"

    if pages_ok == 0:
        raise RuntimeError("Every page failed to process — cannot compute MSRI")

    length_mult = 1.0 + length_weight * math.log(pages_ok)
    payload["length_multiplier"]     = round(length_mult, 4)
    payload["avg_layout_multiplier"] = round(layout_sum / pages_ok, 4)

    scanned_frac = scanned_pages / pages_ok
    payload["scanned_page_fraction"] = round(scanned_frac, 4)
    payload["dominant_scanned"] = scanned_frac > scanned_dominant_fraction

    if payload["dominant_scanned"]:
        # Document-level override: more than half the pages need an OCR step
        # regardless of apparent density, so the normal per-page density
        # formula (which can't see structure in a raster scan) is bypassed.
        # See research_explanantion.md SS7.7 for how `scanned_override` was
        # chosen. factor_contributions are distributed by the formula's own
        # weights so they still sum to overall_msri for downstream analyses
        # that decompose contributions back into basis features.
        payload["overall_msri"] = round(scanned_override, 4)
        payload["factor_contributions"]["text"]    = round(w_t * scanned_override, 4)
        payload["factor_contributions"]["visuals"] = round(w_v * scanned_override, 4)
        payload["factor_contributions"]["tables"]  = round(w_b * scanned_override, 4)
    else:
        # Minority-scanned or fully machine-readable: score normally. A
        # small scanned fraction (e.g. 1-2 stray pages out of 20) is no
        # longer artificially boosted -- it contributes its own low, honest
        # score to the average, matching the annotation guide's instruction
        # not to inflate a document for a couple of non-dominant pages.
        payload["factor_contributions"]["text"]    = round((text_sum   / pages_ok) * length_mult, 4)
        payload["factor_contributions"]["visuals"] = round((visual_sum / pages_ok) * length_mult, 4)
        payload["factor_contributions"]["tables"]  = round((table_sum  / pages_ok) * length_mult, 4)
        payload["overall_msri"] = round((total_score / pages_ok) * length_mult, 4)

    return payload


def _print_result(result):
    f   = result["file"]
    m   = result["overall_msri"]
    N   = result["total_pages"]
    ok  = result.get("pages_processed", N)
    sc  = result["contains_scanned_pages"]
    fc  = result["factor_contributions"]
    alm = result["avg_layout_multiplier"]
    lm  = result["length_multiplier"]
    el  = result.get("elapsed_seconds", "?")
    warn = result.get("warning", "")

    text_pct   = 100 * fc["text"]    / m if m else 0
    visual_pct = 100 * fc["visuals"] / m if m else 0
    table_pct  = 100 * fc["tables"]  / m if m else 0

    print(f"\n{'─'*60}")
    print(f"  {f}")
    pages_label = f"{ok}/{N} pages" if ok < N else f"{N} pages"
    print(f"  Pages: {pages_label}  |  Scanned: {'YES  *** SCANNED ***' if sc else 'NO'}")
    if warn:
        print(f"  ⚠  {warn}")
    print()
    print(f"  Factor Contributions  (each includes layout & length boost)")
    print(f"  {'Factor':<20} {'Score':>8}   {'% of MSRI':>10}")
    print(f"  {'─'*42}")
    print(f"  {'Text     (w=0.20)':<20} {fc['text']:>8.4f}   {text_pct:>9.1f}%")
    print(f"  {'Visuals  (w=0.51)':<20} {fc['visuals']:>8.4f}   {visual_pct:>9.1f}%")
    print(f"  {'Tables   (w=0.30)':<20} {fc['tables']:>8.4f}   {table_pct:>9.1f}%")
    print(f"  {'─'*42}")
    print(f"  {'MSRI (sum)':<20} {m:>8.4f}   {'100.0%':>10}")
    print()
    print(f"  Amplifiers applied:")
    print(f"    Avg layout fragmentation multiplier : ×{alm:.4f}  (box density per page)")
    print(f"    Document length multiplier          : ×{lm:.4f}  (1 + 1.5·log({ok} pages))")
    print(f"  Elapsed: {el}s")


if __name__ == "__main__":
    docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documents")

    _PDF_EXT = ".pdf"
    all_files = sorted(
        f for f in os.listdir(docs_dir)
        if os.path.splitext(f.lower())[1] in ({_PDF_EXT} | _IMAGE_EXTENSIONS)
    )

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"msri_results_{timestamp}.json"
    )

    results      = []
    failed_files = []
    total_start  = time.perf_counter()

    for file_name in all_files:
        path     = os.path.join(docs_dir, file_name)
        ext      = os.path.splitext(file_name.lower())[1]
        is_image = ext in _IMAGE_EXTENSIONS

        print(f"Processing {'[image] ' if is_image else ''}{file_name} ...", end=" ", flush=True)
        t0 = time.perf_counter()
        try:
            if is_image:
                pdf_bytes = _image_to_pdf_bytes(path)
                result = get_pdf_msri(path, _pdf_bytes=pdf_bytes)
                result["source_type"] = "image"
            else:
                result = get_pdf_msri(path)
                result["source_type"] = "pdf"

            result["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
            results.append(result)
            _print_result(result)
        except RuntimeError as e:
            elapsed = round(time.perf_counter() - t0, 3)
            print(f"FAILED — {e}")
            results.append({"file": file_name, "error": str(e), "elapsed_seconds": elapsed})
            failed_files.append(file_name)
        except Exception as e:
            elapsed = round(time.perf_counter() - t0, 3)
            print(f"UNEXPECTED ERROR — {type(e).__name__}: {e}")
            results.append({"file": file_name, "error": f"{type(e).__name__}: {e}",
                            "elapsed_seconds": elapsed})
            failed_files.append(file_name)

        # Write after every file so a crash or Ctrl+C never loses completed work
        with open(output_path, "w") as out:
            json.dump(results, out, indent=2)

    total_elapsed = round(time.perf_counter() - total_start, 3)
    print(f"\n{'─'*60}")
    print(f"Processed {len(all_files)} files in {total_elapsed}s")
    print(f"  Succeeded : {len(all_files) - len(failed_files)}")
    print(f"  Failed    : {len(failed_files)}")
    if failed_files:
        for name in failed_files:
            print(f"    ✗ {name}")
    print(f"Results saved → {output_path}")
