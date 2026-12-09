"""
improved_coefficient.py

Question: can a better VISUAL factor lift Sherlekar's coefficient toward the
human ceiling?  The current factor, min(1, images/5), is raster-only and
saturates. We re-extracted vector-graphic primitives (lines/curves/rects) that
capture charts pdfplumber's image count misses (see extract_visual_signals.py).

FINDING (honest, leave-one-out cross-validated): NO -- but read this in light
of the weight-lock finding (research_explanantion.md SS7.8), not the original
(now-stale) SS7.4. The visual factor is NOT negligible -- after fixing a stale-
data bug, it recovered the LARGEST weight of the three factors (51%, vs 20%
text / 30% tables). What this script actually shows is narrower: making the
EXISTING simple raster-image-count term more sophisticated (adding vector
primitives on top of it) does not help further.
  - Vector-inclusive graphic signals have only modest standalone correlation
    with the gold (partial rho ~0.31-0.35 after controlling for length).
  - That information is ALREADY absorbed by the coefficient's layout /
    box-fragmentation term (box_count includes the visual count).
  - Adding the new signals on top of overall_msri does not improve, and
    slightly degrades, out-of-sample agreement.

Conclusion: the simple visual term is already doing its job well -- it just
needed the correct WEIGHT (51%, recovered empirically), not a richer feature.
The remaining gap to the human ceiling (kappa ~0.34 vs ~0.57) will not close
by tuning pdfplumber visual features further. Redirect effort to table/scanned
detection or an LLM/vision baseline.
"""
import json
import os
from collections import Counter

import numpy as np
import openpyxl

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")  # locked weights (0.20/0.51/0.30), see §7.8
VIS = os.path.join(_HERE, "visual_signals.json")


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


def clamp5(x):
    return min(5, max(1, int(np.floor(x + 0.5))))


def weighted_kappa(y1, y2):
    L = sorted(set(y1) | set(y2)); k = len(L); ix = {l: i for i, l in enumerate(L)}; n = len(y1)
    C = np.zeros((k, k))
    for a, b in zip(y1, y2):
        C[ix[a]][ix[b]] += 1
    w = np.array([[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    po = (w * C).sum() / n
    pe = (w * np.outer(C.sum(1), C.sum(0))).sum() / n / n
    return (po - pe) / (1 - pe) if (1 - pe) else 0.0


def _rank(v):
    v = np.asarray(v, float)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    return ((cs - cnt + cs - 1) / 2.0)[inv]


def spearman(a, b):
    ra = _rank(a) - _rank(a).mean(); rb = _rank(b) - _rank(b).mean()
    d = np.sqrt((ra @ ra) * (rb @ rb)); return float(ra @ rb / d) if d else 0.0


def partial_spearman(a, b, c):
    """Spearman(a,b) controlling for c (all rank-transformed)."""
    ra, rb, rc = _rank(a), _rank(b), _rank(c)
    def resid(y, x):
        X = np.column_stack([np.ones(len(x)), x]); be, *_ = np.linalg.lstsq(X, y, rcond=None); return y - X @ be
    r1, r2 = resid(ra, rc), resid(rb, rc)
    d = np.sqrt((r1 @ r1) * (r2 @ r2)); return float(r1 @ r2 / d) if d else 0.0


def _qlabel(s_train, g_train, s):
    st = np.sort(s_train); fr = Counter(g_train); thr, cum = [], 0.0
    for lab in (1, 2, 3, 4):
        cum += fr.get(lab, 0) / len(g_train); thr.append(cum)
    pct = np.searchsorted(st, s, side="right") / (len(st) + 1)
    for i, t in enumerate(thr):
        if pct < t:
            return i + 1
    return 5


def _fit(X, y):
    A = np.column_stack([np.ones(len(X)), X]); be, *_ = np.linalg.lstsq(A, y, rcond=None); return be[0], be[1:]


def composite_loo(X, y):
    """LOO continuous composite from a multi-feature linear fit."""
    n = len(y); p = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i; b0, bc = _fit(X[m], y[m]); p[i] = b0 + X[i] @ bc
    return p


def eval_loo(score, gold_int, gold_cont):
    """Leave-one-out quantile-calibrated weighted-kappa + spearman."""
    n = len(score)
    pred = [_qlabel(score[np.arange(n) != i],
                    [gold_int[j] for j in range(n) if j != i], score[i]) for i in range(n)]
    return weighted_kappa(gold_int, pred), spearman(pred, gold_cont)


if __name__ == "__main__":
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"]); suc = load_sheet(wb["A2"])
    vs = {norm(k): v for k, v in json.load(open(VIS)).items() if "error" not in v}
    mj = {norm(r["file"]): r for r in json.load(open(MSRI))
          if r.get("overall_msri") and "aggregated_metrics" in r}

    docs = sorted((set(vin) & set(suc)) & set(vs) & set(mj))
    n = len(docs)
    g_cont = np.array([(vin[f] + suc[f]) / 2 for f in docs])
    g_int = [clamp5(v) for v in g_cont]
    ceil = weighted_kappa([vin[f] for f in docs], [suc[f] for f in docs])

    pg = np.array([vs[f]["pages"] or 1 for f in docs])
    logpg = np.log(pg)
    old = np.array([mj[f]["overall_msri"] for f in docs])
    vis_old = np.array([vs[f]["images"] for f in docs], float) / pg
    graph_pp = np.array([vs[f]["images"] + vs[f]["curves"] + vs[f]["rects"] for f in docs], float) / pg
    lines_pp = np.array([vs[f]["lines"] for f in docs], float) / pg

    print(f"\n{'='*70}")
    print(f"  Can a better visual factor lift Sherlekar's coefficient?  (n={n})")
    print(f"{'='*70}")
    print(f"\n  Human ceiling weighted kappa : {ceil:.3f}")

    print(f"\n  Per-page visual signal — contribution BEYOND document length")
    print(f"  (partial Spearman vs gold, controlling for log pages):")
    for name, v in [("old  images/page (raster only)", vis_old),
                    ("new  (images+curves+rects)/page", graph_pp),
                    ("new  lines/page", lines_pp)]:
        print(f"     {name:<34} {partial_spearman(v, g_cont, logpg):+.3f}")

    print(f"\n  Does adding the new signal ON TOP of overall_msri help?")
    print(f"  {'variant':<36}{'w-kappa':>9}{'Spearman':>10}{'%ceil':>7}")
    print(f"  {'-'*62}")
    for name, X in [
        ("overall_msri alone", old.reshape(-1, 1)),
        ("overall_msri + graphics/page", np.column_stack([old, graph_pp])),
        ("overall_msri + lines/page", np.column_stack([old, lines_pp])),
        ("overall_msri + graphics + lines", np.column_stack([old, graph_pp, lines_pp])),
    ]:
        score = old if X.shape[1] == 1 else composite_loo(X, g_cont)
        kw, sp = eval_loo(score, g_int, g_cont)
        print(f"  {name:<36}{kw:>9.3f}{sp:>10.3f}{100*kw/ceil:>6.0f}%")

    print(f"\n  VERDICT: the new visual signals do not lift the coefficient — the")
    print(f"  information is already carried by the layout/box term. The visual")
    print(f"  factor is not the bottleneck. See module docstring.")
    print()
