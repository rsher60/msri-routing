"""The paper's n = 90 evaluation set: gold labels joined to MSRI features."""
import csv
import json
from pathlib import Path


def norm(s):
    """Verbatim copy of regression_weights.norm (the paper's filename join)."""
    s = "".join(str(s).split()).lower()
    for e in (".pdf", ".jpg", ".jpeg", ".png"):
        if s.endswith(e):
            s = s[: -len(e)]
    return s


def load_eval_set(research_dir: Path) -> list[dict]:
    research_dir = Path(research_dir)
    with open(research_dir / "gold_labels_full.csv") as f:
        gold = {norm(r["filename"]): r for r in csv.DictReader(f)}
    msri = json.loads((research_dir / "msri_results_2026-08-16.json").read_text())
    vlm = {norm(v["file"]): v.get("predicted_tier")
           for v in json.loads((research_dir / "vlm_baseline_results.json").read_text())}
    out = []
    for d in msri:
        k = norm(d["file"])
        if k not in gold:
            continue
        g, agg = gold[k], d["aggregated_metrics"]
        out.append({
            "norm": k, "file": d["file"], "path": research_dir / "documents" / d["file"],
            "gold_mean": float(g["gold_mean"]), "gold_tier": int(g["gold_tier"]),
            "overall_msri": d["overall_msri"], "total_boxes": agg["total_boxes"],
            "total_tables": agg["total_tables"], "total_pages": d["total_pages"],
            "total_words": agg["total_words"],
            "table_share": d["factor_contributions"]["tables"] / d["overall_msri"],
            "scanned_page_fraction": d["scanned_page_fraction"],
            "vlm_tier": vlm.get(k),
        })
    return out
