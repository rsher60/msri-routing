"""
extract_visual_signals.py

Re-extracts candidate VISUAL / GRAPHIC signals from the gold-set PDFs, going
beyond pdfplumber's raster-only `page.images` to include vector-drawing
primitives (lines, curves, rects, edges) that represent charts/diagrams.

For each document it records per-page averages of each primitive, so we can
test which visual encoding best predicts the human gold score.

Output: visual_signals.json
"""
import json
import os

import pdfplumber

_HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(_HERE, "documents")
MAX_PAGES = 40  # sample cap so 300-page 10-Ks stay tractable


def extract(path):
    agg = dict(pages=0, words=0, images=0, rects=0, lines=0,
               curves=0, edges=0, img_area=0.0, page_area=0.0)
    with pdfplumber.open(path) as pdf:
        n = min(len(pdf.pages), MAX_PAGES)
        for i in range(n):
            try:
                p = pdf.pages[i]
            except Exception:
                continue
            agg["pages"] += 1
            try:
                agg["words"] += len((p.extract_text() or "").split())
            except Exception:
                pass
            for key, attr in [("images", "images"), ("rects", "rects"),
                              ("lines", "lines"), ("curves", "curves"),
                              ("edges", "edges")]:
                try:
                    agg[key] += len(getattr(p, attr) or [])
                except Exception:
                    pass
            try:
                pa = (p.width or 0) * (p.height or 0)
                agg["page_area"] += pa
                for im in (p.images or []):
                    agg["img_area"] += abs((im["x1"] - im["x0"]) * (im["y1"] - im["y0"]))
            except Exception:
                pass
    return agg


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(DOCS) if f.lower().endswith(".pdf"))
    out = {}
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f[:50]}", flush=True)
        try:
            out[f] = extract(os.path.join(DOCS, f))
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
            out[f] = {"error": str(e)}
    json.dump(out, open(os.path.join(_HERE, "visual_signals.json"), "w"), indent=2)
    print(f"\nWrote visual_signals.json ({len(out)} docs)")
