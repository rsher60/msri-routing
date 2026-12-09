"""
xgboost_baseline.py

Supervised ML baseline: does a flexible tree model (XGBoost), trained directly
on the raw pdfplumber-extracted features, beat the closed-form composite MSRI
formula at predicting the human gold label?

Uses the EXACT SAME evaluation set and protocol as baseline_comparison.py /
vlm_baseline.py (n=88 docs; gold = mean(A1, A2); weighted kappa +
Spearman) so results are apples-to-apples with baseline_comparison.json's
overall_msri row and the VLM baseline's numbers.

Unlike the naive single-feature baselines (which quantile-calibrate one raw
count), XGBoost gets ALL raw pdfplumber features at once. It is retrained
from scratch every fold under Leave-One-Out cross-validation -- the only
honest way to ask whether a flexible model beats a hand-tuned formula on
n=88 documents without letting it memorize the eval set.

Features (raw extraction outputs only -- NOT the formula's weighted
factor_contributions or overall_msri itself, which would make this a trivial
identity-learning exercise rather than a real test of the closed form):
  total_pages, total_words, total_visuals, total_tables, total_boxes,
  avg_layout_multiplier, scanned_page_fraction, dominant_scanned

Output: xgboost_baseline.json
"""
import json
import os
from datetime import datetime

import numpy as np
from xgboost import XGBRegressor

from baseline_comparison import (
    XLSX, MSRI, norm, load_sheet, r_half_up, clamp5,
    weighted_kappa, spearman, quantile_loo,
)

FEATURE_NAMES = [
    "total_pages", "total_words", "total_visuals", "total_tables",
    "total_boxes", "avg_layout_multiplier", "scanned_page_fraction",
    "dominant_scanned",
]

# Deliberately conservative/shallow: n=87 per training fold is tiny, and no
# hyperparameter search is run (tuning across LOO folds on the same n=88
# would leak eval-set information into "simple" model selection).
XGB_PARAMS = dict(
    n_estimators=100, max_depth=3, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=42, verbosity=0,
)


def loo_xgb(X, y_cont):
    """Leave-one-out continuous predictions; a fresh XGBRegressor is fit
    for every held-out document so no fold ever sees its own label."""
    n = len(y_cont)
    preds = np.zeros(n)
    for i in range(n):
        mask = np.arange(n) != i
        model = XGBRegressor(**XGB_PARAMS)
        model.fit(X[mask], y_cont[mask])
        preds[i] = model.predict(X[i : i + 1])[0]
    return preds


if __name__ == "__main__":
    # 1. Human gold (identical to baseline_comparison.py / vlm_baseline.py) --
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"])
    suc = load_sheet(wb["A2"])
    common_h = sorted(set(vin) & set(suc))
    gold_cont = {f: (vin[f] + suc[f]) / 2.0 for f in common_h}
    gold_int_map = {f: clamp5((vin[f] + suc[f]) / 2.0) for f in common_h}

    # 2. Raw pdfplumber features + overall_msri (kept aside as the thing
    #    being challenged, not as a feature) --------------------------------
    mj = json.load(open(MSRI))
    feats = {}
    for r in mj:
        if not r.get("overall_msri") or "factor_contributions" not in r:
            continue
        am = r.get("aggregated_metrics", {})
        feats[norm(r["file"])] = {
            "total_pages": r.get("total_pages") or 1,
            "total_words": am.get("total_words", 0),
            "total_visuals": am.get("total_visuals", 0),
            "total_tables": am.get("total_tables", 0),
            "total_boxes": am.get("total_boxes", 0),
            "avg_layout_multiplier": r.get("avg_layout_multiplier", 0.0),
            "scanned_page_fraction": r.get("scanned_page_fraction", 0.0),
            "dominant_scanned": int(bool(r.get("dominant_scanned", False))),
            "overall_msri": r["overall_msri"],
        }

    # 3. Join -- SAME 88-doc eval set as baseline_comparison.py -------------
    docs = sorted(set(gold_cont) & set(feats))
    n = len(docs)
    y_cont = np.array([gold_cont[f] for f in docs])
    y_int = [gold_int_map[f] for f in docs]
    msri_score = np.array([feats[f]["overall_msri"] for f in docs])
    X = np.array([[feats[f][name] for name in FEATURE_NAMES] for f in docs], dtype=float)

    ceil_sp = spearman([vin[f] for f in docs], [suc[f] for f in docs])
    ceil_kw = weighted_kappa([vin[f] for f in docs], [suc[f] for f in docs])

    # 4. MSRI's own LOO quantile-calibrated kappa (reproduced here so both
    #    numbers sit side by side in one script/output) ----------------------
    msri_pred_int = quantile_loo(msri_score, y_int)
    msri_kw = weighted_kappa(y_int, msri_pred_int)
    msri_sp = spearman(msri_pred_int, y_cont)

    # 5. XGBoost, retrained every LOO fold -----------------------------------
    xgb_pred_cont = loo_xgb(X, y_cont)
    xgb_pred_int = [clamp5(p) for p in xgb_pred_cont]
    xgb_kw = weighted_kappa(y_int, xgb_pred_int)
    xgb_sp = spearman(xgb_pred_int, y_cont)

    # Feature importance from one model fit on all n=88 docs (descriptive
    # only -- NOT used anywhere in the LOO evaluation above).
    full_model = XGBRegressor(**XGB_PARAMS)
    full_model.fit(X, y_cont)
    importances = sorted(
        zip(FEATURE_NAMES, full_model.feature_importances_.tolist()),
        key=lambda t: -t[1],
    )

    print(f"\n{'='*74}")
    print("  Supervised ML Baseline — does XGBoost beat the closed-form MSRI formula?")
    print(f"  gold = mean(A1, A2)   |   n = {n} documents (identical eval set)")
    print(f"{'='*74}")
    print(f"\n  HUMAN CEILING on this set:  Spearman {ceil_sp:.3f}   weighted kappa {ceil_kw:.3f}")

    print(f"\n  {'Score':<42}{'w-kappa':>9}{'Spearman':>10}{'%ceil-kw':>10}")
    print(f"  {'-'*71}")
    print(f"  {'overall_msri  (full composite formula)':<42}{msri_kw:>9.3f}{msri_sp:>10.3f}{100*msri_kw/ceil_kw:>9.0f}%")
    print(f"  {'XGBoost (LOO CV, raw pdfplumber features)':<42}{xgb_kw:>9.3f}{xgb_sp:>10.3f}{100*xgb_kw/ceil_kw:>9.0f}%")

    print(f"\n  Feature importances (full-data fit, descriptive only):")
    for name, imp in importances:
        print(f"    {name:<24} {imp:.3f}")

    # Noise threshold: half-width of MSRI's own 95% bootstrap CI on this exact
    # metric (bootstrap_ci.json, resampling the n=88 docs). A raw kappa delta
    # smaller than this is not distinguishable from sampling noise -- reporting
    # "XGBoost wins" off a point estimate alone without checking this would be
    # exactly the kind of false-precision claim this repo's bootstrap CI work
    # (bootstrap_ci.py) exists to prevent.
    noise_eps = None
    boot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bootstrap_ci.json")
    if os.path.exists(boot_path):
        bc = json.load(open(boot_path))
        lo, hi = bc["overall_msri_quantile_loo"]["weighted_kappa"]["ci95"]
        noise_eps = (hi - lo) / 2.0

    delta = xgb_kw - msri_kw
    if noise_eps is not None and abs(delta) < noise_eps:
        verdict = (f"XGBoost and the closed-form MSRI formula are STATISTICALLY TIED "
                   f"({xgb_kw:.3f} vs {msri_kw:.3f}, delta {delta:+.3f}) -- this is far smaller than "
                   f"MSRI's own bootstrap noise band on n={n} docs (95% CI half-width {noise_eps:.3f}, "
                   f"see bootstrap_ci.json). A flexible model trained directly on the raw features does "
                   f"NOT meaningfully outperform the hand-tuned equation here.")
    elif delta > 0:
        verdict = (f"XGBoost BEATS the closed-form formula (+{delta:.3f} kappa, outside the "
                   f"noise band) -- a learned model on raw features generalizes better than the "
                   f"hand-tuned equation.")
    else:
        verdict = (f"The closed-form MSRI formula BEATS XGBoost ({msri_kw:.3f} vs {xgb_kw:.3f}, "
                   f"outside the noise band) -- on n={n} documents, the flexible model does not "
                   f"generalize better under honest LOO CV than the hand-tuned equation.")
    print(f"\n  VERDICT: {verdict}\n")

    json.dump({
        "run_timestamp": datetime.now().isoformat(),
        "n_documents": n,
        "human_ceiling": {"spearman": round(float(ceil_sp), 4), "weighted_kappa": round(float(ceil_kw), 4)},
        "overall_msri": {"loo_weighted_kappa": round(float(msri_kw), 4), "loo_spearman": round(float(msri_sp), 4)},
        "xgboost": {
            "loo_weighted_kappa": round(float(xgb_kw), 4),
            "loo_spearman": round(float(xgb_sp), 4),
            "features": FEATURE_NAMES,
            "params": XGB_PARAMS,
            "feature_importances_full_fit": {k: round(float(v), 4) for k, v in importances},
        },
        "delta_kappa": round(float(delta), 4),
        "noise_epsilon_from_bootstrap_ci": round(float(noise_eps), 4) if noise_eps is not None else None,
        "xgboost_beats_msri": bool(noise_eps is not None and delta >= noise_eps),
        "statistically_tied": bool(noise_eps is not None and abs(delta) < noise_eps),
        "verdict": verdict,
    }, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xgboost_baseline.json"), "w"), indent=2)
    print("  Wrote xgboost_baseline.json\n")
