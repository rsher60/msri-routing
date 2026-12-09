"""
recalibrate_coefficient.py

Recalibrates Sherlekar's coefficient (the MSRI formula) against a HUMAN gold
label, replacing the degenerate ground_truth.json target.

Steps
-----
1. Build gold = mean(A1, A2) per document  (A3 excluded: she is an
   inter-rater outlier, kappa ~0.13-0.27 vs the other two).
2. Reconstruct the three structural basis features per document from
   msri_results (A_text, A_visual, A_table) plus the raw overall_msri.
3. Fit two calibrations of the coefficient to the gold:
      Model A (scale-only) : gold ~ a + b * overall_msri
      Model B (re-weighted): gold ~ a + b_t*A_text + b_v*A_visual + b_b*A_table
4. Evaluate with leave-one-out cross-validation (honest, out-of-sample):
   weighted Cohen's kappa and Spearman vs the gold, against the human
   ceiling (A1-A2 weighted kappa = 0.56).

Outputs: ground_truth_consensus.json, coefficient_recalibration.json
"""
import json
import os
from datetime import datetime

import numpy as np
import openpyxl

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")  # locked weights (0.20/0.51/0.30), see §7.8

# current formula weights, needed to invert factor_contributions -> basis
W_T0, W_V0, W_B0 = 0.20, 0.51, 0.30
HUMAN_CEILING = 0.5614  # A1-A2 weighted kappa (stale reference value, see printed ceiling for current set)


def norm(s):
    s = "".join(str(s).split()).lower()
    for e in (".pdf", ".jpg", ".jpeg", ".png"):
        if s.endswith(e):
            s = s[: -len(e)]
    return s


def load_sheet(ws):
    out = {}
    it = ws.iter_rows(values_only=True)
    next(it)
    for row in it:
        if not row or row[0] is None or len(row) < 2 or row[1] is None:
            continue
        f = str(row[0]).strip()
        if f.lower().startswith("scanned-") or str(row[1]).strip() == "":
            continue
        out[norm(f)] = int(round(float(row[1])))
    return out


def r_half_up(x):
    return int(np.floor(x + 0.5))


def clamp5(x):
    return min(5, max(1, r_half_up(x)))


def weighted_kappa(y1, y2):
    labels = sorted(set(y1) | set(y2))
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y1)
    conf = np.zeros((k, k))
    for a, b in zip(y1, y2):
        conf[idx[a]][idx[b]] += 1
    w = np.array([[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    row = conf.sum(1)
    col = conf.sum(0)
    p_o = (w * conf).sum() / n
    p_e = (w * np.outer(row, col)).sum() / (n * n)
    return (p_o - p_e) / (1 - p_e) if (1 - p_e) else 0.0


def spearman(a, b):
    def rank(v):
        v = np.asarray(v, float)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        # average ties
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts)
        starts = csum - counts
        avg = (starts + csum - 1) / 2.0
        return avg[inv]
    ra, rb = rank(a), rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.sqrt(ra @ ra) * np.sqrt(rb @ rb)))


def fit_lstsq(X, y):
    """X without intercept column; returns (intercept, coefs)."""
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta[0], beta[1:]


def loo_predict(X, y):
    """Leave-one-out predictions for affine least squares."""
    n = len(y)
    preds = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        b0, bc = fit_lstsq(X[mask], y[mask])
        preds[i] = b0 + X[i] @ bc
    return preds


def quantile_labels(score_train, gold_train, score_eval):
    """
    Rank/quantile calibration: place each eval score at its percentile within
    the training scores, then assign a 1-5 label so the predicted class
    frequencies reproduce the training gold frequencies. Preserves spread
    (unlike least squares, which shrinks toward the mean).
    """
    from collections import Counter
    st = np.sort(score_train)
    freq = Counter(gold_train)
    ntr = len(gold_train)
    thresh, cum = [], 0.0
    for lab in (1, 2, 3, 4):
        cum += freq.get(lab, 0) / ntr
        thresh.append(cum)
    out = []
    for s in np.atleast_1d(score_eval):
        pct = np.searchsorted(st, s, side="right") / (len(st) + 1)
        lab = 5
        for i, t in enumerate(thresh):
            if pct < t:
                lab = i + 1
                break
        out.append(lab)
    return out


def quantile_loo(score, gold_int):
    """Leave-one-out quantile-calibrated integer predictions."""
    n = len(score)
    preds = []
    for i in range(n):
        mask = np.arange(n) != i
        preds.append(quantile_labels(score[mask],
                                     [gold_int[j] for j in range(n) if j != i],
                                     score[i])[0])
    return preds


if __name__ == "__main__":
    # 1. Human gold ---------------------------------------------------------
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"])
    suc = load_sheet(wb["A2"])
    common_h = sorted(set(vin) & set(suc))
    gold_cont = {f: (vin[f] + suc[f]) / 2.0 for f in common_h}     # continuous
    gold_int = {f: clamp5((vin[f] + suc[f]) / 2.0) for f in common_h}

    # 2. Structural features ------------------------------------------------
    mj = json.load(open(MSRI))
    feats = {}
    for r in mj:
        if not r.get("overall_msri") or "factor_contributions" not in r:
            continue
        fc = r["factor_contributions"]
        feats[norm(r["file"])] = {
            "overall": r["overall_msri"],
            "A_text": fc["text"] / W_T0,
            "A_vis": fc["visuals"] / W_V0,
            "A_tab": fc["tables"] / W_B0,
        }

    # 3. Join ---------------------------------------------------------------
    docs = sorted(set(gold_cont) & set(feats))
    n = len(docs)
    y_cont = np.array([gold_cont[f] for f in docs])
    y_int = [gold_int[f] for f in docs]
    overall = np.array([feats[f]["overall"] for f in docs])
    Xb = np.array([[feats[f]["A_text"], feats[f]["A_vis"], feats[f]["A_tab"]] for f in docs])

    # Human ceiling on THIS evaluation set (apples-to-apples)
    vv = [vin[f] for f in docs]
    ss = [suc[f] for f in docs]
    ceil_sp = spearman(vv, ss)
    ceil_kw = weighted_kappa(vv, ss)

    # Baseline: uncalibrated raw coefficient (rank only; scale meaningless)
    base_sp = spearman(overall, y_cont)

    # Model A: scale-only calibration
    b0A, bcA = fit_lstsq(overall.reshape(-1, 1), y_cont)
    predA_loo = loo_predict(overall.reshape(-1, 1), y_cont)
    predA_int = [clamp5(p) for p in predA_loo]
    kwA = weighted_kappa(y_int, predA_int)
    spA = spearman(predA_loo, y_cont)

    # Model B: re-weighted calibration
    b0B, bcB = fit_lstsq(Xb, y_cont)
    predB_loo = loo_predict(Xb, y_cont)
    predB_int = [clamp5(p) for p in predB_loo]
    kwB = weighted_kappa(y_int, predB_int)
    spB = spearman(predB_loo, y_cont)

    # Model C: quantile / rank calibration (preserves spread), LOO
    predC_int = quantile_loo(overall, y_int)
    kwC = weighted_kappa(y_int, predC_int)
    spC = spearman(predC_int, y_cont)

    # recovered relative internal weights (normalize positive parts)
    pos = np.clip(bcB, 0, None)
    relw = pos / pos.sum() if pos.sum() else pos

    # 4. Report -------------------------------------------------------------
    print(f"\n{'='*68}")
    print(f"  Sherlekar's Coefficient — Recalibration against Human Gold")
    print(f"  gold = mean(A1, A2)   |   n = {n} documents")
    print(f"{'='*68}")
    print(f"\n  HUMAN CEILING on this {n}-doc set (what to beat):")
    print(f"     Spearman rho    : {ceil_sp:.3f}")
    print(f"     weighted kappa  : {ceil_kw:.3f}")
    print(f"  Baseline raw coefficient   Spearman rho : {base_sp:.3f}  "
          f"({100*base_sp/ceil_sp:.0f}% of rank ceiling)")

    print(f"\n  {'Calibration model':<34}{'w-kappa':>9}{'Spearman':>10}  {'% of κ-ceiling':>14}")
    print(f"  {'-'*66}")
    for name, kw, sp in [
        ("A: linear scale (a + b*MSRI)", kwA, spA),
        ("B: linear re-weighted factors", kwB, spB),
        ("C: quantile / rank calibration", kwC, spC),
    ]:
        print(f"  {name:<34}{kw:>9.3f}{sp:>10.3f}  {100*kw/ceil_kw:>12.0f}%")

    print(f"\n  (all leave-one-out cross-validated — honest out-of-sample numbers)")
    print(f"  NOTE: linear models (A,B) shrink predictions to the mean and")
    print(f"        collapse toward tier 3 -> poor kappa. Quantile calibration (C)")
    print(f"        preserves the 1-5 spread and is the right mapping for this scale.")

    print(f"\n  Model A calibration:  gold = {b0A:.3f} + {bcA[0]:.4f} * overall_msri")
    print(f"  Model B calibration:  gold = {b0B:.3f} + "
          f"{bcB[0]:.4f}*A_text + {bcB[1]:.4f}*A_vis + {bcB[2]:.4f}*A_tab")
    print(f"  Model B recovered internal weights (text/vis/tab): "
          f"{relw[0]:.2f} / {relw[1]:.2f} / {relw[2]:.2f}")
    print(f"    (original formula weights were 0.40 / 0.30 / 0.30)")

    # 5. Write outputs ------------------------------------------------------
    consensus = [
        {
            "filename": f,
            "a1": vin[f],
            "a2": suc[f],
            "gold_mean": round(gold_cont[f], 1),
            "gold": gold_int[f],
            "disagreement": vin[f] != suc[f],
        }
        for f in common_h
    ]
    json.dump(consensus, open(os.path.join(_HERE, "ground_truth_consensus.json"), "w"), indent=2)

    recal = {
        "run_timestamp": datetime.now().isoformat(),
        "n_documents": n,
        "gold_definition": "mean(A1, A2), A3 excluded (IRR outlier)",
        "human_ceiling_eval_set": {
            "spearman": round(float(ceil_sp), 4),
            "weighted_kappa": round(float(ceil_kw), 4),
        },
        "baseline_raw_spearman": round(base_sp, 4),
        "model_C_quantile": {
            "method": "rank/quantile calibration to gold class frequencies (LOO)",
            "loo_weighted_kappa": round(float(kwC), 4),
            "loo_spearman": round(float(spC), 4),
        },
        "model_A_scale_only": {
            "formula": "gold = a + b*overall_msri",
            "a": round(float(b0A), 4), "b": round(float(bcA[0]), 4),
            "loo_weighted_kappa": round(float(kwA), 4),
            "loo_spearman": round(float(spA), 4),
        },
        "model_B_reweighted": {
            "formula": "gold = a + b_t*A_text + b_v*A_vis + b_b*A_tab",
            "a": round(float(b0B), 4),
            "b_text": round(float(bcB[0]), 4),
            "b_vis": round(float(bcB[1]), 4),
            "b_tab": round(float(bcB[2]), 4),
            "recovered_internal_weights": {
                "text": round(float(relw[0]), 4),
                "visuals": round(float(relw[1]), 4),
                "tables": round(float(relw[2]), 4),
            },
            "loo_weighted_kappa": round(float(kwB), 4),
            "loo_spearman": round(float(spB), 4),
        },
    }
    json.dump(recal, open(os.path.join(_HERE, "coefficient_recalibration.json"), "w"), indent=2)

    print(f"\n  Wrote ground_truth_consensus.json  ({len(consensus)} docs, "
          f"{sum(c['disagreement'] for c in consensus)} disagreements)")
    print(f"  Wrote coefficient_recalibration.json")
    print()
