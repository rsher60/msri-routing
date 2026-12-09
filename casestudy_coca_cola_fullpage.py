"""
casestudy_coca_cola_fullpage.py

Re-runs the "does reading every page recover the correct tier?" case study
for 10k-coca-cola-2025.pdf that msri_vlm_ollama_baseline.md and the paper's
RQ4 discussion cite -- but that case study was run ad-hoc in a prior session
and never persisted to a file, and its conclusion ("recovers tier 3, matching
gold") was drawn against the PRE-reconciliation gold (2 vs 3 -> gold_int=3).
Post-reconciliation (A1+A2 both rescored it 5/5), gold is now 5.

This script re-renders all pages of the document (not the usual 3-page
sample) and re-scores every single page with the same local Ollama
qwen2.5vl:3b model, same system prompt, same per-page-then-max aggregation
rule used everywhere else in the VLM baseline -- so the result is a fresh,
persisted, reproducible number to check against the CURRENT gold (5), not a
re-assertion of an old memory note.

Output: casestudy_coca_cola_fullpage.json (written incrementally, resumable).
"""
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import vlm_baseline as vb  # reuse SYSTEM_PROMPT, _call_ollama_single, rubric

DOC_PATH = os.path.join(_HERE, "documents", "10k-coca-cola-2025.pdf")
PAGES_DIR = os.path.join(_HERE, "vlm_pages", "10k-coca-cola-2025-FULL")
OUT_PATH = os.path.join(_HERE, "casestudy_coca_cola_fullpage.json")
MODEL = "qwen2.5vl:3b"
DPI = 110


def render_all_pages():
    import fitz
    os.makedirs(PAGES_DIR, exist_ok=True)
    doc = fitz.open(DOC_PATH)
    n = doc.page_count
    zoom = DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)
    page_files = []
    for i in range(n):
        fp = os.path.join(PAGES_DIR, f"page{i+1}.jpg")
        if not os.path.exists(fp):
            pix = doc[i].get_pixmap(matrix=mat)
            if hasattr(pix, "pil_save"):
                pix.pil_save(fp, format="JPEG", quality=82)
            else:
                pix.save(fp)
        page_files.append(fp)
    doc.close()
    return page_files


def _parse(text):
    t = text.strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    if t.startswith("```"):
        t = t.strip("`").lstrip("json").strip()
    return json.loads(t)


def main():
    print(f"Rendering all pages of {os.path.basename(DOC_PATH)} at {DPI} DPI ...")
    page_files = render_all_pages()
    n_pages = len(page_files)
    print(f"  {n_pages} pages -> {PAGES_DIR}")

    results = []
    if os.path.exists(OUT_PATH):
        prior = json.load(open(OUT_PATH))
        results = prior.get("per_page", [])
        print(f"  Resuming: {len(results)} pages already scored")
    done_pages = {r["page"] for r in results}

    t_start = time.perf_counter()
    for i, pf in enumerate(page_files):
        page_name = os.path.basename(pf)
        if page_name in done_pages:
            continue
        print(f"[{i+1}/{n_pages}] {page_name} ...", end=" ", flush=True)
        try:
            text, elapsed, usage = vb._call_ollama_single(MODEL, pf)
            parsed = _parse(text)
            tier = int(parsed["predicted_tier"])
            results.append({
                "page": page_name, "tier": tier,
                "reasoning": parsed.get("reasoning", ""),
                "elapsed_seconds": round(elapsed, 3),
            })
            print(f"tier={tier} ({elapsed:.1f}s)")
        except Exception as e:
            print(f"FAILED: {type(e).__name__}: {e}")
            results.append({"page": page_name, "tier": None, "error": str(e)})

        # write after every page so a crash/interrupt never loses progress
        json.dump({
            "file": "10k-coca-cola-2025.pdf",
            "n_pages_total": n_pages,
            "n_pages_scored": len([r for r in results if r.get("tier") is not None]),
            "model": MODEL,
            "per_page": results,
        }, open(OUT_PATH, "w"), indent=2)

    ok = [r["tier"] for r in results if r.get("tier") is not None]
    total_elapsed = time.perf_counter() - t_start
    from collections import Counter
    dist = Counter(ok)
    max_tier = max(ok) if ok else None

    print(f"\n{'='*60}")
    print(f"  Done: {len(ok)}/{n_pages} pages scored in {total_elapsed/60:.1f} min")
    print(f"  Per-page tier distribution: {dict(sorted(dist.items()))}")
    print(f"  Max-aggregated predicted tier: {max_tier}")
    print(f"{'='*60}")

    final = json.load(open(OUT_PATH))
    final["max_aggregated_tier"] = max_tier
    final["tier_distribution"] = {str(k): v for k, v in sorted(dist.items())}
    final["total_elapsed_seconds"] = round(total_elapsed, 1)
    json.dump(final, open(OUT_PATH, "w"), indent=2)
    print(f"  Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
