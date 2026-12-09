"""
bootstrap_ci.py

Publication-readiness checklist item #5 (research_explanantion.md §9): the
headline weighted-kappa / Spearman numbers in coefficient_recalibration.json
and baseline_comparison.json are point estimates only, from a single n=88
leave-one-out pass. This script adds nonparametric bootstrap confidence
intervals so the paper can report an interval, not just a point estimate.

Method
------
Percentile bootstrap over documents: resample the n=88 documents with
replacement B times. For each resample, recompute (a) the human ceiling
(A1-A2 weighted kappa / Spearman) and (b) the coefficient's
leave-one-out quantile-calibrated weighted kappa / Spearman, using the exact
same estimators as recalibrate_coefficient.py and baseline_comparison.py.
Report the 2.5th/97.5th percentiles of each bootstrap distribution as a 95% CI.

This is the standard resampling-based alternative to an analytic CI for a
statistic (LOO kappa) that has no simple closed-form variance formula.
"""
import json
import os
from collections import Counter

import numpy as np
import openpyxl

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")

B = 2000          # bootstrap replicates
SEED = 20260816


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
    y1 = np.asarray(y1); y2 = np.asarray(y2)
    labels = sorted(set(y1.tolist()) | set(y2.tolist()))
    k = len(labels)
    if k < 2:
        return 1.0
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y1)
    conf = np.zeros((k, k))
    for a, b in zip(y1, y2):
        conf[idx[a]][idx[b]] += 1
    w = np.array([[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    row = conf.sum(1); col = conf.sum(0)
    p_o = (w * conf).sum() / n
    p_e = (w * np.outer(row, col)).sum() / (n * n)
    return (p_o - p_e) / (1 - p_e) if (1 - p_e) else 0.0


def spearman(a, b):
    def rank(v):
        v = np.asarray(v, float)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts); starts = csum - counts
        avg = (starts + csum - 1) / 2.0
        return avg[inv]
    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = np.sqrt(ra @ ra) * np.sqrt(rb @ rb)
    return float((ra @ rb) / denom) if denom else 0.0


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


def ci(dist, point):
    lo, hi = np.percentile(dist, [2.5, 97.5])
    return point, lo, hi


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)

    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"])
    suc = load_sheet(wb["A2"])
    common_h = sorted(set(vin) & set(suc))
    gold_cont = {f: (vin[f] + suc[f]) / 2.0 for f in common_h}
    gold_int = {f: clamp5((vin[f] + suc[f]) / 2.0) for f in common_h}

    mj = json.load(open(MSRI))
    overall_feat = {}
    for r in mj:
        if not r.get("overall_msri") or "factor_contributions" not in r:
            continue
        overall_feat[norm(r["file"])] = r["overall_msri"]

    docs = sorted(set(gold_cont) & set(overall_feat))
    n = len(docs)
    vv = np.array([vin[f] for f in docs])
    ss = np.array([suc[f] for f in docs])
    y_int = np.array([gold_int[f] for f in docs])
    y_cont = np.array([gold_cont[f] for f in docs])
    score = np.array([overall_feat[f] for f in docs])

    point_ceil_kw = weighted_kappa(vv, ss)
    point_ceil_sp = spearman(vv, ss)
    point_preds = quantile_loo(score, y_int.tolist())
    point_form_kw = weighted_kappa(y_int, point_preds)
    point_form_sp = spearman(np.array(point_preds), y_cont)

    boot_ceil_kw, boot_ceil_sp = [], []
    boot_form_kw, boot_form_sp = [], []

    for b in range(B):
        idx = rng.integers(0, n, size=n)
        vv_b, ss_b = vv[idx], ss[idx]
        boot_ceil_kw.append(weighted_kappa(vv_b, ss_b))
        boot_ceil_sp.append(spearman(vv_b, ss_b))

        score_b = score[idx]
        y_int_b = y_int[idx].tolist()
        y_cont_b = y_cont[idx]
        preds_b = quantile_loo(score_b, y_int_b)
        boot_form_kw.append(weighted_kappa(np.array(y_int_b), preds_b))
        boot_form_sp.append(spearman(np.array(preds_b), y_cont_b))

    results = {
        "n_documents": n,
        "n_bootstrap": B,
        "seed": SEED,
        "method": "percentile bootstrap, resampling documents with replacement; "
                  "coefficient metric is re-run through full LOO quantile "
                  "calibration on each resample",
        "human_ceiling": {
            "weighted_kappa": {"point": round(point_ceil_kw, 4),
                                "ci95": [round(float(x), 4) for x in np.percentile(boot_ceil_kw, [2.5, 97.5])]},
            "spearman": {"point": round(point_ceil_sp, 4),
                         "ci95": [round(float(x), 4) for x in np.percentile(boot_ceil_sp, [2.5, 97.5])]},
        },
        "overall_msri_quantile_loo": {
            "weighted_kappa": {"point": round(point_form_kw, 4),
                                "ci95": [round(float(x), 4) for x in np.percentile(boot_form_kw, [2.5, 97.5])]},
            "spearman": {"point": round(point_form_sp, 4),
                         "ci95": [round(float(x), 4) for x in np.percentile(boot_form_sp, [2.5, 97.5])]},
        },
    }

    out_path = os.path.join(_HERE, "bootstrap_ci.json")
    json.dump(results, open(out_path, "w"), indent=2)

    print(f"\n{'='*68}")
    print(f"  Bootstrap 95% CIs  (n={n} docs, B={B} resamples)")
    print(f"{'='*68}")
    print(f"\n  Human ceiling:")
    print(f"    weighted kappa : {point_ceil_kw:.3f}  [{results['human_ceiling']['weighted_kappa']['ci95'][0]:.3f}, "
          f"{results['human_ceiling']['weighted_kappa']['ci95'][1]:.3f}]")
    print(f"    Spearman rho   : {point_ceil_sp:.3f}  [{results['human_ceiling']['spearman']['ci95'][0]:.3f}, "
          f"{results['human_ceiling']['spearman']['ci95'][1]:.3f}]")
    print(f"\n  overall_msri (LOO quantile-calibrated):")
    print(f"    weighted kappa : {point_form_kw:.3f}  [{results['overall_msri_quantile_loo']['weighted_kappa']['ci95'][0]:.3f}, "
          f"{results['overall_msri_quantile_loo']['weighted_kappa']['ci95'][1]:.3f}]")
    print(f"    Spearman rho   : {point_form_sp:.3f}  [{results['overall_msri_quantile_loo']['spearman']['ci95'][0]:.3f}, "
          f"{results['overall_msri_quantile_loo']['spearman']['ci95'][1]:.3f}]")
    print(f"\n  Wrote {out_path}\n")
