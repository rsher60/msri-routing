"""
kappa_pairwise.py

Pairwise Cohen's Kappa between the three human validators
(A1, A3, A2) from
'annotator_scores.xlsx'.

Scanned documents (filenames starting with "scanned-") are excluded. Each pair
is scored on the documents BOTH members of that pair scored, matched by
normalized filename.
"""
import os
from itertools import combinations

import openpyxl

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")

SCORERS = ["A1", "A3", "A2"]


def norm(s):
    s = "".join(str(s).split()).lower()
    for ext in (".pdf", ".jpg", ".jpeg", ".png"):
        if s.endswith(ext):
            s = s[: -len(ext)]
    return s


def load_sheet(ws):
    """{normalized_filename: int_score}, skipping header/blank/scanned rows."""
    out = {}
    it = ws.iter_rows(values_only=True)
    next(it)
    for row in it:
        if not row or row[0] is None or len(row) < 2 or row[1] is None:
            continue
        fname = str(row[0]).strip()
        if fname.lower().startswith("scanned-"):
            continue
        if str(row[1]).strip() == "":
            continue
        out[norm(fname)] = int(round(float(row[1])))
    return out


def cohen_kappa(y1, y2, weighted=False):
    labels = sorted(set(y1) | set(y2))
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y1)
    conf = [[0] * k for _ in range(k)]
    for a, b in zip(y1, y2):
        conf[idx[a]][idx[b]] += 1
    row = [sum(conf[i]) for i in range(k)]
    col = [sum(conf[i][j] for i in range(k)) for j in range(k)]
    if weighted:
        w = [[1 - abs(i - j) / (k - 1) for j in range(k)] for i in range(k)]
        p_o = sum(w[i][j] * conf[i][j] for i in range(k) for j in range(k)) / n
        p_e = sum(w[i][j] * row[i] * col[j] for i in range(k) for j in range(k)) / (n * n)
    else:
        p_o = sum(conf[i][i] for i in range(k)) / n
        p_e = sum(row[i] * col[i] for i in range(k)) / (n * n)
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) != 0 else 0.0
    return round(kappa, 4), round(p_o, 4)


def interp(k):
    return (
        "Poor"        if k < 0.20 else
        "Fair"        if k < 0.40 else
        "Moderate"    if k < 0.60 else
        "Substantial" if k < 0.80 else
        "Almost Perfect"
    )


if __name__ == "__main__":
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    scores = {name: load_sheet(wb[name]) for name in SCORERS}

    print(f"\n{'='*70}")
    print("  MSRI Pairwise Inter-Rater Reliability (3 human validators)")
    print(f"{'='*70}")
    print(f"  Scored (non-scanned): "
          + ", ".join(f"{n.split()[0]}={len(scores[n])}" for n in SCORERS))

    rows = []
    for a, b in combinations(SCORERS, 2):
        common = sorted(set(scores[a]) & set(scores[b]))
        ya = [scores[a][f] for f in common]
        yb = [scores[b][f] for f in common]
        n = len(common)
        exact = sum(1 for x, y in zip(ya, yb) if x == y)
        w1 = sum(1 for x, y in zip(ya, yb) if abs(x - y) <= 1)
        ku, _ = cohen_kappa(ya, yb, weighted=False)
        kw, _ = cohen_kappa(ya, yb, weighted=True)
        rows.append((f"{a.split()[0]} - {b.split()[0]}", n, ku, kw, exact, w1))

    print(f"\n  {'Pair':<22}{'n':>4}{'kappa':>9}{'w-kappa':>9}{'exact':>8}{'within1':>9}")
    print(f"  {'-'*63}")
    for name, n, ku, kw, ex, w1 in rows:
        print(f"  {name:<22}{n:>4}{ku:>9}{kw:>9}{100*ex/n:>7.0f}%{100*w1/n:>8.0f}%")

    print(f"\n  Interpretation (weighted kappa, the right ordinal metric):")
    for name, n, ku, kw, ex, w1 in rows:
        print(f"    {name:<22} w-kappa {kw}  -> {interp(kw)}")

    best_u = max(rows, key=lambda r: r[2])
    best_w = max(rows, key=lambda r: r[3])
    print(f"\n  Highest unweighted kappa : {best_u[0]}  ({best_u[2]})")
    print(f"  Highest weighted kappa   : {best_w[0]}  ({best_w[3]})")
    print()
