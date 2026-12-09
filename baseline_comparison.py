"""
baseline_comparison.py

Gap #2 from the publication checklist: does Sherlekar's Coefficient (the full
composite formula) actually beat trivial single-feature baselines at
predicting the human gold label? If a naive feature like raw page count does
almost as well, the composite formula isn't earning its complexity.

Uses the EXACT SAME evaluation set and protocol as recalibrate_coefficient.py
(n=66 docs; gold = mean(A1, A2); leave-one-out quantile calibration;
weighted kappa + Spearman) so results are apples-to-apples with
coefficient_recalibration.json's Model C (kappa 0.301, Spearman 0.466) and the
human ceiling (kappa 0.603, Spearman 0.775).

Baselines tested (each is a SINGLE raw count, log-scaled where the formula
itself log-scales the equivalent term, quantile-calibrated the same way the
composite score is):
  - page count           (total_pages)
  - word count            (total_words)
  - image/visual count    (total_visuals)
  - table count            (total_tables)
  - box count              (total_boxes = paragraphs + tables + visuals;
                            this is the single feature the formula's own
                            length multiplier is built from)

Output: baseline_comparison.json
"""
import json
import os
from collections import Counter
from datetime import datetime

import numpy as np
import openpyxl

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")  # locked weights (0.20/0.51/0.30), see §7.8
W_T0, W_V0, W_B0 = 0.20, 0.51, 0.30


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
    row, col = conf.sum(1), conf.sum(0)
    p_o = (w * conf).sum() / n
    p_e = (w * np.outer(row, col)).sum() / (n * n)
    return (p_o - p_e) / (1 - p_e) if (1 - p_e) else 0.0


def spearman(a, b):
    def rank(v):
        v = np.asarray(v, float)
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts)
        starts = csum - counts
        return ((starts + csum - 1) / 2.0)[inv]
    ra, rb = rank(a) - rank(a).mean(), rank(b) - rank(b).mean()
    d = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / d) if d else 0.0


def quantile_labels(score_train, gold_train, score_eval):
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
    n = len(score)
    preds = []
    for i in range(n):
        mask = np.arange(n) != i
        preds.append(quantile_labels(score[mask],
                                     [gold_int[j] for j in range(n) if j != i],
                                     score[i])[0])
    return preds


if __name__ == "__main__":
    # 1. Human gold (identical to recalibrate_coefficient.py) ---------------
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"])
    suc = load_sheet(wb["A2"])
    common_h = sorted(set(vin) & set(suc))
    gold_cont = {f: (vin[f] + suc[f]) / 2.0 for f in common_h}
    gold_int_map = {f: clamp5((vin[f] + suc[f]) / 2.0) for f in common_h}

    # 2. Structural features (raw counts + overall_msri) --------------------
    mj = json.load(open(MSRI))
    feats = {}
    for r in mj:
        if not r.get("overall_msri") or "factor_contributions" not in r:
            continue
        am = r.get("aggregated_metrics", {})
        feats[norm(r["file"])] = {
            "overall": r["overall_msri"],
            "pages": r.get("total_pages") or 1,
            "words": am.get("total_words", 0),
            "visuals": am.get("total_visuals", 0),
            "tables": am.get("total_tables", 0),
            "boxes": am.get("total_boxes", 0),
        }

    # 3. Join — SAME 66-doc eval set as recalibrate_coefficient.py ----------
    docs = sorted(set(gold_cont) & set(feats))
    n = len(docs)
    y_cont = np.array([gold_cont[f] for f in docs])
    y_int = [gold_int_map[f] for f in docs]

    ceil_sp = spearman([vin[f] for f in docs], [suc[f] for f in docs])
    ceil_kw = weighted_kappa([vin[f] for f in docs], [suc[f] for f in docs])

    overall = np.array([feats[f]["overall"] for f in docs])
    pages = np.array([feats[f]["pages"] for f in docs], float)
    words = np.array([feats[f]["words"] for f in docs], float)
    visuals = np.array([feats[f]["visuals"] for f in docs], float)
    tables = np.array([feats[f]["tables"] for f in docs], float)
    boxes = np.array([feats[f]["boxes"] for f in docs], float)

    candidates = [
        ("overall_msri  (full composite formula)", overall),
        ("page count",                              pages),
        ("log(1 + page count)",                      np.log1p(pages)),
        ("word count",                                words),
        ("log(1 + word count)",                       np.log1p(words)),
        ("image/visual count",                         visuals),
        ("table count",                                 tables),
        ("box count  (paragraphs+tables+visuals)",       boxes),
        ("log(1 + box count)",                            np.log1p(boxes)),
    ]

    print(f"\n{'='*74}")
    print("  Baseline Comparison — does the composite formula beat naive counts?")
    print(f"  gold = mean(A1, A2)   |   n = {n} documents (identical eval set)")
    print(f"{'='*74}")
    print(f"\n  HUMAN CEILING on this set:  Spearman {ceil_sp:.3f}   weighted kappa {ceil_kw:.3f}")

    print(f"\n  {'Score':<42}{'w-kappa':>9}{'Spearman':>10}{'%ceil-kw':>10}")
    print(f"  {'-'*71}")
    results = []
    for name, score in candidates:
        pred_int = quantile_loo(score, y_int)
        kw = weighted_kappa(y_int, pred_int)
        sp = spearman(pred_int, y_cont)
        results.append((name, kw, sp))
        print(f"  {name:<42}{kw:>9.3f}{sp:>10.3f}{100*kw/ceil_kw:>9.0f}%")

    msri_kw = results[0][1]
    best = max(results[1:], key=lambda r: r[1])  # exclude overall_msri itself
    print(f"\n  overall_msri weighted kappa : {msri_kw:.3f}")
    print(f"  Best single naive baseline  : {best[0]}  (kappa {best[1]:.3f})")
    if msri_kw > best[1] + 1e-9:
        print(f"  VERDICT: composite formula BEATS the best naive baseline "
              f"(+{msri_kw-best[1]:.3f} kappa) — the extra structure earns its keep.")
    elif abs(msri_kw - best[1]) < 1e-9:
        print(f"  VERDICT: composite formula TIES the best naive baseline — "
              f"no evidence yet that combining features beats using one alone.")
    else:
        print(f"  VERDICT: a single naive count MATCHES OR BEATS the composite "
              f"formula ({best[1]:.3f} vs {msri_kw:.3f}) — the composite's extra "
              f"structure is not (yet) earning its complexity on this eval set.")
    print()

    json.dump({
        "run_timestamp": datetime.now().isoformat(),
        "n_documents": n,
        "human_ceiling": {"spearman": round(float(ceil_sp), 4), "weighted_kappa": round(float(ceil_kw), 4)},
        "results": [
            {"score": name, "loo_weighted_kappa": round(float(kw), 4), "loo_spearman": round(float(sp), 4),
             "pct_of_ceiling_kappa": round(100 * kw / ceil_kw, 1)}
            for name, kw, sp in results
        ],
        "best_naive_baseline": best[0],
        "overall_msri_kappa": round(float(msri_kw), 4),
        "composite_beats_best_naive": bool(msri_kw > best[1] + 1e-9),
    }, open(os.path.join(_HERE, "baseline_comparison.json"), "w"), indent=2)
    print("  Wrote baseline_comparison.json")
    print()
