"""Pre-registered analysis: does MSRI predict extraction loss?

Run: python -c "from extraction_loss.analysis import run_analysis; run_analysis()"
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from extraction_loss.config import CONFIG_PATH, config_sha256, load_config
from extraction_loss.extract import load_cached
from extraction_loss.goldset import load_eval_set
from extraction_loss.loss import doc_losses, table_row_loss

RESEARCH_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = Path(__file__).with_name("results.json")
METRICS = ["sequence_loss", "text_loss", "order_loss", "table_row_loss"]


def _pairs(*cols):
    arr = np.array([[np.nan if v is None else float(v) for v in c] for c in cols])
    return arr[:, ~np.isnan(arr).any(axis=0)]


def _rho_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rho per row of 2-D arrays (ties averaged)."""
    rx, ry = rankdata(x, axis=-1), rankdata(y, axis=-1)
    rx = rx - rx.mean(-1, keepdims=True)
    ry = ry - ry.mean(-1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rx * ry).sum(-1) / den


def _ci(vals: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1 - level) / 2 * 100
    return [float(np.nanpercentile(vals, a)), float(np.nanpercentile(vals, 100 - a))]


def spearman_ci(x, y, n_boot: int, seed: int) -> dict:
    x, y = _pairs(x, y)
    n = len(x)
    if n < 3:
        return {"rho": None, "ci": [None, None], "n": n}
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    return {"rho": float(_rho_rows(x, y)), "ci": _ci(_rho_rows(x[idx], y[idx])), "n": n}


def paired_rho_diff(x1, x2, y, n_boot: int, seed: int) -> dict:
    x1, x2, y = _pairs(x1, x2, y)
    n = len(y)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    diff = float(_rho_rows(x1, y) - _rho_rows(x2, y))
    boots = _rho_rows(x1[idx], y[idx]) - _rho_rows(x2[idx], y[idx])
    ci = _ci(boots)
    return {"diff": diff, "ci": ci, "excludes_zero": bool(ci[0] > 0 or ci[1] < 0), "n": n}


def partial_spearman(x, y, control) -> float:
    x, y, c = _pairs(x, y, control)
    rx, ry, rc = rankdata(x), rankdata(y), rankdata(c)
    A = np.column_stack([np.ones_like(rc), rc])

    def resid(v):
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]

    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def auc_high_loss(pred, loss) -> float | None:
    p, l = _pairs(pred, loss)
    high = l >= np.median(l)
    if high.all() or not high.any():
        return None
    return float(roc_auc_score(high, p))


def _family(file: str) -> str:
    return re.split(r"[-_]", file, maxsplit=1)[0].lower()


def compute_doc_table(eval_set: list[dict], loader=load_cached, n: int = 4,
                      min_cells: int = 2) -> list[dict]:
    rows = []
    for d in eval_set:
        cheap, ref = loader("cheap", d["norm"]), loader("reference", d["norm"])
        row = {k: v for k, v in d.items() if k != "path"}
        row["family"] = _family(d["file"])
        if cheap is None or ref is None or "error" in ref:
            row.update({"missing": True, "error": (ref or {}).get("error", "not cached")})
            row.update({m: None for m in METRICS})
            rows.append(row)
            continue
        cheap_text = "\n".join(cheap["pages"])
        ref_text = "\n".join(p["markdown"] for p in ref["pages"])
        ref_rows = [r for p in ref["pages"] for t in p["tables"] for r in t]
        row.update({"missing": False, "error": None})
        row.update(doc_losses(ref_text, cheap_text, n))
        row["table_row_loss"] = table_row_loss(ref_rows, cheap_text.split("\n"), min_cells)
        rows.append(row)
    return rows


def prereg_commit() -> str:
    rel = CONFIG_PATH.relative_to(RESEARCH_DIR).as_posix()
    out = subprocess.run(["git", "log", "--format=%H", "--reverse", "--", rel],
                         cwd=RESEARCH_DIR, capture_output=True, text=True, check=True)
    return out.stdout.split()[0]


def _check_prereg() -> str:
    h = prereg_commit()
    rel = CONFIG_PATH.relative_to(RESEARCH_DIR).as_posix()
    frozen = subprocess.run(["git", "show", f"{h}:{rel}"], cwd=RESEARCH_DIR,
                            capture_output=True, check=True).stdout
    if hashlib.sha256(frozen).hexdigest() != config_sha256():
        raise RuntimeError(f"analysis_config.json differs from the pre-registered version at {h}")
    return h


def run_analysis() -> dict:
    commit = _check_prereg()
    cfg = load_config()
    nb, seed, n = cfg["n_bootstrap"], cfg["bootstrap_seed"], cfg["ngram_n"]
    table = compute_doc_table(load_eval_set(RESEARCH_DIR), n=n, min_cells=cfg["table_row_min_cells"])
    primary = [r for r in table if not r["missing"]]
    cut = cfg["sensitivity_set"]["scanned_page_fraction_lt"]
    sets = {"primary": primary, "sensitivity": [r for r in primary if r["scanned_page_fraction"] < cut]}

    def col(rows, k):
        return [r[k] for r in rows]

    secondary = {
        s: {m: {p: spearman_ci(col(rows, p), col(rows, m), nb, seed) for p in cfg["predictors"]}
            for m in METRICS}
        for s, rows in sets.items()}
    results = {
        "prereg_commit": commit,
        "config_sha256": config_sha256(),
        "n_primary": len(sets["primary"]),
        "n_sensitivity": len(sets["sensitivity"]),
        "missing": [{"norm": r["norm"], "error": r["error"]} for r in table if r["missing"]],
        "primary": spearman_ci(col(primary, "overall_msri"), col(primary, "sequence_loss"), nb, seed),
        "primary_comparison": paired_rho_diff(col(primary, "overall_msri"), col(primary, "total_boxes"),
                                              col(primary, "sequence_loss"), nb, seed),
        "sensitivity": {
            "msri": spearman_ci(col(sets["sensitivity"], "overall_msri"),
                                col(sets["sensitivity"], "sequence_loss"), nb, seed),
            "comparison": paired_rho_diff(col(sets["sensitivity"], "overall_msri"),
                                          col(sets["sensitivity"], "total_boxes"),
                                          col(sets["sensitivity"], "sequence_loss"), nb, seed)},
        "secondary": {"exploratory": True, **secondary},
        "decomposition": {"exploratory": True,
                          "partial_spearman_table_share_vs_table_row_loss_given_msri":
                              partial_spearman(col(primary, "table_share"), col(primary, "table_row_loss"),
                                               col(primary, "overall_msri"))},
        "auc": {"exploratory": True, "high_loss": "sequence_loss >= median of primary set",
                **{p: auc_high_loss(col(primary, p), col(primary, "sequence_loss"))
                   for p in cfg["predictors"]}},
        "per_doc": table,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2, default=str))
    return results
