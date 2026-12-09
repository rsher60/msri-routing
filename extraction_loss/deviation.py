"""Disclosed post-hoc sensitivity analysis (NOT pre-registered).

The final code review found two reference-side artifacts the frozen metric counts
as loss: Docling markdown escapes/placeholders (`&amp;`, `<!-- image -->`, link
URLs) and merged table cells repeated across columns. The pre-registered metric
and results.json are left untouched; this module re-runs the same tests with the
artifacts removed and writes results_artifact_sensitivity.json.

Run: python -m extraction_loss.deviation
"""
import html
import json
import re
from pathlib import Path

from extraction_loss.analysis import (METRICS, RESEARCH_DIR, _check_prereg, paired_rho_diff,
                                      spearman_ci)
from extraction_loss.config import load_config
from extraction_loss.extract import load_cached
from extraction_loss.goldset import load_eval_set

OUT_PATH = Path(__file__).with_name("results_artifact_sensitivity.json")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")


def clean_docling_markdown(md: str) -> str:
    md = _COMMENT.sub(" ", md)
    md = _LINK.sub(r"\1", md)
    md = html.unescape(md)
    return re.sub(r"[ \t]+", " ", md).strip()


def collapse_repeated_cells(row: list[str]) -> list[str]:
    out: list[str] = []
    for c in row:
        if not out or c != out[-1]:
            out.append(c)
    return out


def _clean_loader(kind: str, norm: str):
    d = load_cached(kind, norm)
    if kind != "reference" or d is None or "pages" not in d:
        return d
    return {**d, "pages": [{**p, "markdown": clean_docling_markdown(p["markdown"]),
                            "tables": [[collapse_repeated_cells([html.unescape(c) for c in r]) for r in t]
                                       for t in p["tables"]]} for p in d["pages"]]}


def run_sensitivity() -> dict:
    from extraction_loss.analysis import compute_doc_table

    commit = _check_prereg()
    cfg = load_config()
    nb, seed = cfg["n_bootstrap"], cfg["bootstrap_seed"]
    rows = [r for r in compute_doc_table(load_eval_set(RESEARCH_DIR), loader=_clean_loader,
                                         n=cfg["ngram_n"], min_cells=cfg["table_row_min_cells"])
            if not r["missing"]]
    sens = [r for r in rows if r["scanned_page_fraction"] < cfg["sensitivity_set"]["scanned_page_fraction_lt"]]

    def col(rs, k):
        return [r[k] for r in rs]

    res = {
        "pre_registered": False,
        "reason": "final code review: Docling markdown artifacts and repeated merged cells counted as loss",
        "prereg_commit": commit,
        "n_primary": len(rows),
        "primary": spearman_ci(col(rows, "overall_msri"), col(rows, "sequence_loss"), nb, seed),
        "primary_comparison": paired_rho_diff(col(rows, "overall_msri"), col(rows, "total_boxes"),
                                              col(rows, "sequence_loss"), nb, seed),
        "sensitivity": spearman_ci(col(sens, "overall_msri"), col(sens, "sequence_loss"), nb, seed),
        "by_metric": {m: {p: spearman_ci(col(rows, p), col(rows, m), nb, seed) for p in cfg["predictors"]}
                      for m in METRICS},
        "per_doc": [{"norm": r["norm"], **{m: r[m] for m in METRICS}} for r in rows],
    }
    OUT_PATH.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    r = run_sensitivity()
    print(json.dumps({k: r[k] for k in ("n_primary", "primary", "primary_comparison", "sensitivity")}, indent=2))
