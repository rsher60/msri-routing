"""
test_bmax_sweep.py

Tests whether the table achievement cap (b_max=3 tables/page) is losing
signal on table-dense documents. Reprocesses the full corpus with a higher
b_max, keeping everything else (weights, t_max, v_max) at current defaults,
then evaluates with the SAME quantile-calibration method used for the
production 0.457 kappa baseline -- so this isolates the cap's effect only.

Does not touch msri-forumla.py or its canonical msri_results_2026-08-16.json.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(_HERE, "documents")

spec = importlib.util.spec_from_file_location("msri_formula", os.path.join(_HERE, "msri-forumla.py"))
msri_formula = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msri_formula)

B_MAX_NEW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
_IMAGE_EXTENSIONS = msri_formula._IMAGE_EXTENSIONS


def main():
    all_files = sorted(
        f for f in os.listdir(DOCS_DIR)
        if os.path.splitext(f.lower())[1] in ({".pdf"} | _IMAGE_EXTENSIONS)
    )
    results = []
    t0 = time.perf_counter()
    for i, file_name in enumerate(all_files, 1):
        path = os.path.join(DOCS_DIR, file_name)
        ext = os.path.splitext(file_name.lower())[1]
        is_image = ext in _IMAGE_EXTENSIONS
        try:
            if is_image:
                pdf_bytes = msri_formula._image_to_pdf_bytes(path)
                result = msri_formula.get_pdf_msri(path, b_max=B_MAX_NEW, _pdf_bytes=pdf_bytes)
                result["source_type"] = "image"
            else:
                result = msri_formula.get_pdf_msri(path, b_max=B_MAX_NEW)
                result["source_type"] = "pdf"
            results.append(result)
        except Exception as e:
            results.append({"file": file_name, "error": f"{type(e).__name__}: {e}"})
        print(f"  [{i}/{len(all_files)}] {file_name}", flush=True)

    elapsed = time.perf_counter() - t0
    out_path = os.path.join(_HERE, f"msri_results_bmax{B_MAX_NEW}.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print(f"\nWrote {out_path}  ({len(results)} docs, {elapsed:.1f}s total)")


if __name__ == "__main__":
    main()
