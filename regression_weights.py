"""
regression_weights.py

Recalibrates the MSRI formula's dimension weights (text/visual/table) via
linear regression against the reconciled human gold labels.

Gold source: gold_labels_full.csv (n=86: 39 rescored docs [32 agree + 7 still
disagree] + 47 originally-agreed docs; 7 "can't find document" NAs already
dropped). This is the auditable CSV artifact, not the raw xlsx -- makes the
join and every row's provenance (rescored vs. original_agreement) inspectable.

Approach
--------
1. Gold target: gold_mean (continuous mean of A1 & A2) per doc.
2. Predictors: reconstruct each doc's raw (un-weighted) 0-1 dimension score
   by dividing msri_results' factor_contributions by the CURRENT live
   formula weights (w_t=0.20, w_v=0.51, w_b=0.30, from msri-forumla.py):
       A_text = contrib_text / 0.20
       A_vis  = contrib_visuals / 0.51
       A_tab  = contrib_tables / 0.30
3. OLS: gold_mean ~ a + b_t*A_text + b_v*A_vis + b_b*A_tab
4. New candidate weights: clip negative coefs to 0, normalize to sum to 1.
5. Honest evaluation: leave-one-out CV (refit per fold), weighted kappa
   (quadratic) + Spearman, compared against:
     - human ceiling (A1 vs A2, this eval set)
     - current fixed-weight formula's own LOO performance under the SAME
       linear-model evaluation (i.e. Model A: gold ~ a + b*overall_msri,
       which keeps the current 0.20/0.51/0.30 mix fixed and only rescales)
     - current formula's best calibration (quantile, from
       recalibrate_coefficient.py) as the bar the new weights must clear
       before we'd swap them into production.

Outputs: regression_weights.json
"""
import csv
import json
import os
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
GOLD_CSV = os.path.join(_HERE, "gold_labels_full.csv")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")

# current live formula weights (msri-forumla.py: w_t=0.20, w_v=0.51, w_b=0.30)
W_T0, W_V0, W_B0 = 0.20, 0.51, 0.30

# reference numbers from recalibrate_coefficient.py's last run, for comparison
CURRENT_FORMULA_QUANTILE_LOO_KW = 0.378   # Model C: quantile-calibrated, current weights
CURRENT_FORMULA_SCALE_ONLY_LOO_KW = 0.278  # Model A: linear rescale, current weights


def norm(s):
    s = "".join(str(s).split()).lower()
    for e in (".pdf", ".jpg", ".jpeg", ".png"):
        if s.endswith(e):
            s = s[: -len(e)]
    return s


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
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts)
        starts = csum - counts
        avg = (starts + csum - 1) / 2.0
        return avg[inv]
    ra, rb = rank(a), rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    return float((ra @ rb) / (np.sqrt(ra @ ra) * np.sqrt(rb @ rb)))


def fit_lstsq(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta[0], beta[1:]


def loo_predict(X, y):
    n = len(y)
    preds = np.empty(n)
    for i in range(n):
        mask = np.arange(n) != i
        b0, bc = fit_lstsq(X[mask], y[mask])
        preds[i] = b0 + X[i] @ bc
    return preds


def quantile_labels(score_train, gold_train, score_eval):
    """Rank/quantile calibration: place eval score at its percentile within
    training scores, then assign a 1-5 label so predicted class frequencies
    reproduce the training gold frequencies. Preserves spread (unlike least
    squares, which shrinks toward the mean)."""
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
    # 1. Gold from the reconciled CSV ---------------------------------------
    gold_cont = {}
    provenance = {}
    with open(GOLD_CSV, newline="") as f:
        for row in csv.DictReader(f):
            k = norm(row["filename"])
            gold_cont[k] = float(row["gold_mean"])
            provenance[k] = row["source"]

    # 2. Structural features, reconstructed to raw (un-weighted) dimensions --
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

    # 3. Join ------------------------------------------------------------
    docs = sorted(set(gold_cont) & set(feats))
    n = len(docs)
    y_cont = np.array([gold_cont[f] for f in docs])
    y_int = [clamp5(gold_cont[f]) for f in docs]
    overall = np.array([feats[f]["overall"] for f in docs])
    Xb = np.array([[feats[f]["A_text"], feats[f]["A_vis"], feats[f]["A_tab"]] for f in docs])

    n_rescored = sum(1 for f in docs if provenance[f] == "rescored")
    n_original = n - n_rescored

    # 4. Regression: recover new weights (full-data fit, descriptive) -------
    b0, bc = fit_lstsq(Xb, y_cont)
    pos = np.clip(bc, 0, None)
    new_w = pos / pos.sum() if pos.sum() else pos

    # 5. Honest LOO CV evaluation of the regression-based weights -----------
    #    (linear scaling only -- shrinks toward the mean, for reference)
    predB_loo = loo_predict(Xb, y_cont)
    predB_int = [clamp5(p) for p in predB_loo]
    kwB = weighted_kappa(y_int, predB_int)
    spB = spearman(predB_loo, y_cont)

    # 5b. Model D: new weights + quantile calibration, fully nested LOO -----
    #     Per fold: refit weights on training data only, build the composite
    #     (weighted-sum, no intercept -- same shape as overall_msri) using
    #     those fold-specific weights, then quantile-calibrate against the
    #     training fold's gold distribution. Both the weights AND the
    #     calibration thresholds are re-derived per fold -- no leakage.
    predD_int = []
    fold_weights = []
    for i in range(n):
        mask = np.arange(n) != i
        b0f, bcf = fit_lstsq(Xb[mask], y_cont[mask])
        posf = np.clip(bcf, 0, None)
        wf = posf / posf.sum() if posf.sum() else posf
        fold_weights.append(wf)
        composite = Xb @ wf  # same weights applied to every doc this fold
        train_composite = composite[mask]
        train_gold_int = [y_int[j] for j in range(n) if j != i]
        pred = quantile_labels(train_composite, train_gold_int, composite[i])[0]
        predD_int.append(pred)
    kwD = weighted_kappa(y_int, predD_int)
    spD = spearman(predD_int, y_cont)
    fold_weights = np.array(fold_weights)
    fold_w_mean = fold_weights.mean(axis=0)
    fold_w_std = fold_weights.std(axis=0)

    # 6. Report ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print(f"  Regression-based weight recalibration (source: gold_labels_full.csv)")
    print(f"  n = {n} documents  ({n_rescored} rescored, {n_original} original_agreement)")
    print(f"{'='*70}")
    print(f"\n  Regression fit (full data, descriptive):")
    print(f"    gold_mean = {b0:.3f} + {bc[0]:.4f}*A_text + {bc[1]:.4f}*A_vis + {bc[2]:.4f}*A_tab")
    print(f"\n  NEW candidate weights (text / visual / table), normalized to sum 1:")
    print(f"    {new_w[0]:.3f} / {new_w[1]:.3f} / {new_w[2]:.3f}")
    print(f"  CURRENT live weights (msri-forumla.py):")
    print(f"    {W_T0:.3f} / {W_V0:.3f} / {W_B0:.3f}")

    print(f"\n  {'Model':<44}{'w-kappa':>9}{'Spearman':>10}")
    print(f"  {'-'*63}")
    print(f"  {'New weights, linear scale-only (LOO)':<44}{kwB:>9.3f}{spB:>10.3f}")
    print(f"  {'Current weights, scale-only (LOO)':<44}{CURRENT_FORMULA_SCALE_ONLY_LOO_KW:>9.3f}{'--':>10}")
    print(f"  {'Current weights, quantile-calib (LOO)':<44}{CURRENT_FORMULA_QUANTILE_LOO_KW:>9.3f}{'--':>10}")
    print(f"  {'NEW weights + quantile-calib (LOO)':<44}{kwD:>9.3f}{spD:>10.3f}")

    print(f"\n  Model D fold-refit weights (text/vis/tab), mean +/- std across {n} LOO folds:")
    print(f"    {fold_w_mean[0]:.3f} +/- {fold_w_std[0]:.3f}  /  "
          f"{fold_w_mean[1]:.3f} +/- {fold_w_std[1]:.3f}  /  "
          f"{fold_w_mean[2]:.3f} +/- {fold_w_std[2]:.3f}")

    verdict_vs_scale = "BEATS" if kwB > CURRENT_FORMULA_SCALE_ONLY_LOO_KW else "does NOT beat"
    verdict_vs_quantile_B = "BEATS" if kwB > CURRENT_FORMULA_QUANTILE_LOO_KW else "does NOT beat"
    verdict_D = "BEATS" if kwD > CURRENT_FORMULA_QUANTILE_LOO_KW else "does NOT beat"
    print(f"\n  VERDICT (Model B, linear only): new weights {verdict_vs_scale} current weights' own "
          f"scale-only calibration ({kwB:.3f} vs {CURRENT_FORMULA_SCALE_ONLY_LOO_KW:.3f}),")
    print(f"           but {verdict_vs_quantile_B} the current formula's best result "
          f"({kwB:.3f} vs {CURRENT_FORMULA_QUANTILE_LOO_KW:.3f}).")
    print(f"\n  VERDICT (Model D, new weights + quantile calib): {verdict_D} the current formula's "
          f"best result ({kwD:.3f} vs {CURRENT_FORMULA_QUANTILE_LOO_KW:.3f}).")
    if kwD > CURRENT_FORMULA_QUANTILE_LOO_KW:
        print(f"  --> New weights + quantile calibration is the best combination found. "
              f"Recommend adopting new weights.")
    elif abs(kwD - CURRENT_FORMULA_QUANTILE_LOO_KW) < 0.02:
        print(f"  --> New weights + quantile calibration ties the current formula within noise. "
              f"No strong evidence to change weights.")
    else:
        print(f"  --> Current weights + quantile calibration remains the best combination. "
              f"Do not adopt new weights.")

    out = {
        "run_timestamp": datetime.now().isoformat(),
        "gold_source": "gold_labels_full.csv",
        "n_documents": n,
        "n_rescored": n_rescored,
        "n_original_agreement": n_original,
        "regression_fit": {
            "formula": "gold_mean = a + b_t*A_text + b_v*A_vis + b_b*A_tab",
            "a": round(float(b0), 4),
            "b_text": round(float(bc[0]), 4),
            "b_vis": round(float(bc[1]), 4),
            "b_tab": round(float(bc[2]), 4),
        },
        "new_weights_text_vis_tab": [round(float(w), 4) for w in new_w],
        "current_weights_text_vis_tab": [W_T0, W_V0, W_B0],
        "model_B_linear_scale_only": {
            "loo_weighted_kappa": round(float(kwB), 4),
            "loo_spearman": round(float(spB), 4),
            "beats_current_scale_only": bool(kwB > CURRENT_FORMULA_SCALE_ONLY_LOO_KW),
            "beats_current_quantile_calib": bool(kwB > CURRENT_FORMULA_QUANTILE_LOO_KW),
        },
        "model_D_new_weights_plus_quantile_calib": {
            "method": "nested LOO: weights AND quantile thresholds refit per fold from training data only",
            "loo_weighted_kappa": round(float(kwD), 4),
            "loo_spearman": round(float(spD), 4),
            "fold_weights_mean_text_vis_tab": [round(float(w), 4) for w in fold_w_mean],
            "fold_weights_std_text_vis_tab": [round(float(w), 4) for w in fold_w_std],
            "beats_current_quantile_calib": bool(kwD > CURRENT_FORMULA_QUANTILE_LOO_KW),
        },
        "current_formula_reference": {
            "scale_only_loo_weighted_kappa": CURRENT_FORMULA_SCALE_ONLY_LOO_KW,
            "quantile_calib_loo_weighted_kappa": CURRENT_FORMULA_QUANTILE_LOO_KW,
        },
        "recommendation": (
            "adopt_new_weights" if kwD > CURRENT_FORMULA_QUANTILE_LOO_KW
            else "tie_within_noise" if abs(kwD - CURRENT_FORMULA_QUANTILE_LOO_KW) < 0.02
            else "keep_current_weights"
        ),
    }
    json.dump(out, open(os.path.join(_HERE, "regression_weights.json"), "w"), indent=2)
    print(f"\n  Wrote regression_weights.json")
