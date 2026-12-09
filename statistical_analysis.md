# Statistical Analysis Notes: LOO, Quantile Calibration, and Bootstrap CIs

This document exists to answer, precisely and with worked examples grounded in the
actual n=90 corpus, the three methodology questions a careful reviewer (or a
demanding thesis advisor) will ask first: *why leave-one-out cross-validation, why
quantile calibration instead of a normal regression fit, and why a bootstrap on top
of both of those.* It also documents a data-integrity issue found while building
these examples — a stale conclusion in the VLM case study — what it does and does
not affect, and the verification in progress to close it out.

Every number below is reproducible from the scripts named in each section, run
against the current, fully-reconciled n=90 gold label (`gold_labels_full.csv`,
locked 2026-08-19 — see the gold-label reconciliation memory for that history).

---

## 1. The pipeline, in one picture

Three layers, nested inside each other, each solving a distinct problem:

```
Bootstrap (2,000 resamples, percentile CI)
  └── Leave-one-out (90 folds, one document held out per fold)
        └── Quantile calibration (continuous score -> 1-5 label)
```

| Layer | Problem it solves | Solved by |
|---|---|---|
| Quantile calibration | A naive numeric fit collapses predictions to the middle tier | Rank-based, frequency-matched label assignment |
| Leave-one-out | A calibration fit and scored on the same data is optimistically biased | Refit the calibration 90 times, once per held-out document |
| Bootstrap | The resulting κ has no closed-form sampling-variance formula | Resample documents with replacement, rerun the full LOO pipeline per resample |

Each layer is necessary on its own; none of them substitutes for either of the
others. The rest of this document works through each in turn.

---

## 2. Why quantile (rank) calibration

**Source:** `recalibrate_coefficient.py::quantile_labels`, `quantile_loo`

### The problem it fixes

`overall_msri` is a continuous, unbounded score (~0.6–14 across the corpus). To
score it against 1–5 gold labels with weighted κ, it first has to become an
integer 1–5 prediction. The obvious approach — ordinary least squares,
`gold ≈ a + b·score` — minimizes squared error, which means that whenever the
score-to-gold relationship is noisy (as it is here, well short of the human
ceiling), the fitted predictions get pulled toward the mean. Round those
clustered-near-the-middle predictions to the nearest integer and nearly
everything lands on tier 3, regardless of the true label. That isn't "the
formula is bad" — it's "predicts the modal class for almost every document,"
which craters weighted κ specifically, since κ measures agreement *above
chance*, and always guessing the same label earns almost none of that.

**Concrete evidence this isn't hypothetical:** switching only the calibration
method (linear → quantile), with zero change to the underlying formula, moved
weighted κ from 0.085 to 0.301 at an earlier stage of the project, and from
0.278 to 0.378 at the final n=90 evaluation — over 3× purely from the mapping
method. See `research_explanantion.md §7.3` and `msri_paper.md` Table 3
(Model A vs. Model C).

### The mechanism

`quantile_labels(score_train, gold_train, score_eval)` never looks at the
numeric *scale* of the score — only its *rank*. Two steps:

1. From the training gold labels, compute cumulative class frequencies:
   `P(gold ≤ 1)`, `P(gold ≤ 2)`, `P(gold ≤ 3)`, `P(gold ≤ 4)`.
2. For a new document, compute its percentile rank among the training scores,
   and assign whichever label bucket that percentile falls into.

The effect: if 25.6% of the training corpus is gold=4, then by construction
roughly the top-next 25.6% of the score distribution gets predicted label 4.
The predicted label distribution is *forced* to reproduce the shape of the
training gold distribution — it can never collapse to all-3s. Its only
failure mode is putting the wrong documents into the right-shaped buckets,
which is a far more forgiving error for κ than "predicts one label for
everyone."

### Worked example (real n=90 data)

Document: `arxiv_2308.12400.pdf` — gold tier 3, `original_agreement`
provenance (no reconciliation ambiguity).

Full-corpus (n=90) gold tier counts: `{1: 5, 2: 15, 3: 21, 4: 23, 5: 26}`
→ cumulative thresholds `P(gold ≤ 1..4)` = `[0.056, 0.222, 0.456, 0.711]`.

This document's raw `overall_msri` is `3.87`, which sits at the 64th
percentile of scores in the corpus — above the tier-3 boundary (0.456) but
below the tier-4 boundary (0.711) — so quantile calibration predicts **tier
4**. Actual gold is **3**: a one-tier miss, exactly the kind of near-miss
weighted κ is built to treat as a small error rather than a total one (also
the concrete reason the paper uses *weighted* κ, not plain κ: a 1-vs-4
mismatch on a five-tier scale is not the same failure as a 1-vs-5).

---

## 3. Why leave-one-out cross-validation

**Source:** `recalibrate_coefficient.py::quantile_loo`, `loo_predict`;
`xgboost_baseline.py`; `regression_weights.py`

### The problem it fixes

The calibration above has to be *fit* — the cumulative thresholds come from
training gold labels. If those thresholds are fit on the full n=90 set
*including* the document being predicted, the calibration has effectively
seen that document's own gold label before being scored on it. That's
leakage, and it's optimistically biased: fitting and testing on the same data
is a standard way to make a method look better than it generalizes.

### Why LOO specifically, given n=90

- **A single held-out split** (e.g. 70/20) throws away training data the
  corpus can't spare, and the result depends on which documents happen to
  land in the test set — noisy, and not reproducible without a fixed seed.
- **k-fold** (5 or 10 folds) is a reasonable middle ground but still trains
  on fewer than 90 documents per fold, and fold assignment is still a source
  of run-to-run variance.
- **Leave-one-out** trains the calibration on 89 documents every time — the
  most data possible per fit — while still producing a genuinely unseen
  prediction for every single document. n=90 honest out-of-sample
  predictions, fully deterministic (no seed to fix or disclose), which
  matters given the paper's reproducibility claim.

### Worked example, continued

With `arxiv_2308.12400.pdf` held out, the training-fold tier-3 count drops
from 21 to 20 (removing this document removes one tier-3 example), so the
thresholds shift slightly: `P(gold ≤ 1..4)` = `[0.056, 0.225, 0.449, 0.708]`
on 89 documents, vs. `[0.056, 0.222, 0.456, 0.711]` on all 90. Small shift
here — but it's the whole point: this document's own gold label never
touches the threshold computation used to score it.

### Where else LOO is applied

- **XGBoost baseline** — necessarily LOO; a supervised model evaluated on its
  own training data isn't a meaningful baseline at all.
- **Weight-recovery regression** (`regression_weights.py`, Model D) — *nested*
  LOO: per fold, both the OLS regression recovering `w_text/w_vis/w_tab` *and*
  the quantile thresholds are refit from training data only. Zero leakage
  between the two fitting steps.

### Where LOO is deliberately *not* applied

The VLM baseline emits a 1–5 label zero-shot, with nothing fit to the data at
all — there is nothing to leave out. This is also why the RQ4 comparison
table is annotated "training data required? No / Yes (labels) / No" — MSRI
and the VLM both skip a labeled-training step, but MSRI still uses LOO for
its calibration, while the VLM has no calibration step to protect.

---

## 4. Why bootstrap confidence intervals

**Source:** `bootstrap_ci.py`

### The problem it fixes

The LOO-quantile-calibrated κ (0.378) is a single point estimate. There is no
closed-form formula for its sampling variance: κ is already a ratio of two
estimated quantities (observed vs. chance-expected weighted agreement),
computed on top of a 90-fold LOO loop, computed on top of a rank-based
calibration. Too many nested moving parts for an analytic variance formula —
this is exactly the situation a nonparametric bootstrap is for.

### The mechanism

Percentile bootstrap, resampling at the *document* level, `B=2000` replicates,
fixed seed `20260816` (exact reproducibility):

1. Draw n=90 document indices **with replacement** (so some documents appear
   2–3 times in a resample, others zero times).
2. Re-run the **entire** LOO-quantile-calibration pipeline from scratch on
   this resampled set — not just recompute κ on existing predictions, but
   genuinely refit thresholds and re-derive predictions per fold on the
   resampled data.
3. Record κ and Spearman ρ. Repeat 2,000 times.
4. The 95% CI is the 2.5th and 97.5th percentiles of those 2,000 κ values.

The human-ceiling CI is computed **in the same loop iteration**, reusing the
identical resample index each time — so the ceiling's CI and the formula's CI
are paired on the same 2,000 resamples, not two independent bootstrap runs.
This is a point in favor of the paper's headline claim: it makes "the two
intervals don't overlap" a slightly stronger statement than two unrelated
bootstraps happening not to overlap by chance.

### An honest wrinkle worth knowing

Because resampling is with replacement, a document can appear more than once
in a given bootstrap replicate. When the inner LOO loop "holds out" one
occurrence of that document, the training fold can still contain a
*duplicate* of the same document. So within a single bootstrap replicate,
"leave-one-out" means leaving out one *slot*, not fully removing that
document's information from training. This is a known, generally-accepted
simplification in nested bootstrap-LOO designs and a second-order effect, not
a serious bias — but it's the kind of detail a statistically sharp reviewer
might probe, and the honest answer is "yes, this is a simplification,
acknowledged."

### Why it matters for the paper's central claim

MSRI's LOO-quantile κ is 0.378 with 95% CI **[0.24, 0.51]**; the human
ceiling is 0.863 with CI **[0.78, 0.93]** — computed under an identical,
leakage-free, paired-bootstrap protocol. The intervals don't overlap. That
non-overlap is the paper's evidence that the gap to human-level agreement is
real and not just sampling noise, and it depends on all three layers being
done correctly: quantile calibration keeps the formula's score from being
unfairly crushed by a bad scale mapping, LOO keeps that calibration honest,
and the bootstrap turns a single number into a defensible interval instead of
an implied — and false — claim of exact precision.

---

## 5. Issue found: a stale conclusion in the VLM case study

### What happened

While building the worked example in §2, `10k-coca-cola-2025.pdf` was the
first candidate (it's the document the RQ4 VLM case study is built around).
Checking its gold label surfaced a discrepancy:

| | A1 | A2 | gold_mean | gold (int) |
|---|---|---|---|---|
| **Pre-reconciliation** (`.bak-pre-reconciliation-2026-08-18`) | 2 | 3 | 2.5 | **3** |
| **Final, reconciled** (`gold_labels_full.csv`, provenance `rescored`) | 5 | 5 | 5.0 | **5** |

The document's gold label moved from **3 to 5** during the two-stage
reconciliation (§ Gold Labels) — both annotators independently re-scored it
and converged on 5, a 2-tier shift from the original 2-vs-3 disagreement.

The paper and artifact's RQ4 discussion currently state that reading all 139
pages of this document and max-aggregating the VLM's per-page predictions
"recovers the correct tier (3)... matching gold" — based on an ad-hoc,
un-persisted run from a prior session, against the **pre-reconciliation**
gold of 3. That specific sentence is now unverifiable against a saved
artifact and, on the numbers on record (per-page tier distribution: 121
pages tier-1, 11 tier-2, 6 tier-3 — max-aggregated tier 3), would be a
**miss** against the current gold of 5, not a match.

### What does *not* need correcting

Every quantitative headline number in the paper was checked and confirmed
**unaffected**, for a specific, verifiable reason: `vlm_baseline.py`'s
`metrics` command re-derives gold fresh from the current source file on every
run (`cmd_metrics`: *"Re-derive gold fresh from the CURRENT xlsx rather than
trusting each result's stored gold_int/gold_cont... gold labels can be
revised afterward"*) — it does not trust a stored snapshot. Re-running it live
during this investigation reproduced the exact numbers already in the paper:

```
$ python3 vlm_baseline.py metrics
  Weighted kappa vs gold : 0.057
  Spearman rho           : 0.224
```

This matches `vlm_baseline_metrics.json` (written 2026-08-19 19:49, i.e.
*after* the final reconciliation) exactly. The same is true of MSRI's own
headline κ=0.378 and XGBoost's κ=0.332 — both come from scripts
(`recalibrate_coefficient.py`, `xgboost_baseline.py`, `bootstrap_ci.py`) that
read gold fresh from `gold_labels_full.csv` / the current xlsx every time
they run, not from a cached value. **The only thing at risk was the one
illustrative sentence that was generated by hand, once, outside the
reproducible pipeline, and never re-checked after reconciliation** — which is
exactly the failure mode `cmd_metrics`'s "re-derive gold fresh" design was
built to prevent for everything else.

### Verification: confirmed by a fresh, persisted re-run

`casestudy_coca_cola_fullpage.py` re-rendered and re-scored **all 139 pages**
of the document with the same model (`qwen2.5vl:3b`, temperature 0.0, same
system prompt) used everywhere else in the VLM baseline, writing
incrementally to `casestudy_coca_cola_fullpage.json`. Runtime: 55.4 minutes
(139 pages, ~24s/page median). One page (`page67.jpg`) initially failed to
parse — the model emitted valid JSON with one stray trailing `}` — and was
manually recovered from the otherwise-legible response rather than re-queried
(a retry at temperature 0.0 reproduced byte-identical output, so re-querying
would not have changed anything).

**Final, complete result — 139/139 pages:**

| Per-page tier | Pages |
|---|---|
| 1 | 121 |
| 2 | 11 |
| 3 | 7 |
| 4, 5 | 0 |

**Max-aggregated predicted tier: 3.** This is essentially identical to the
un-persisted memory-recorded run from the prior session (121/11/6 at tier
3, vs. this run's 121/11/7 at tier 3 — the one-page difference is exactly
the manually-recovered `page67.jpg`) — so this is not a fluke or a
model-drift artifact, it is a stable, reproducible read of this specific
document by this specific model.

**Confirmed: this is a miss, not a match.** Current, reconciled gold is 5.
The VLM never rated *any single page* of this 139-page document above tier
3, even reading every page. The original framing — "reading all 139 pages
recovers the correct tier, evidence that the model's capability is there but
sparse sampling misses it" — does not hold up against the corrected gold.
The corrected framing is more interesting, not less: **this local VLM has a
per-page rating ceiling that exhaustive reading does not overcome.** Whatever
makes this document a genuine tier-5 (per two independent human annotators
converging on 5/5) is not fully legible to this model on any individual
page — the failure is not (only) a sampling problem, it may be a capability
ceiling. Confirming that would need a stronger VLM or a look at what a tier-5
page in this document actually contains that the model is underrating; both
are flagged as future work, not resolved here.

---

## 6. Answer to "does this change our results?"

**No change to any headline statistical claim.** MSRI's κ=0.378 [0.24, 0.51],
XGBoost's κ=0.332, the VLM's aggregate κ=0.057 [via 3-page sampling] and every
bootstrap CI in the paper are computed by scripts that read gold fresh at run
time and have been confirmed, by live re-run, to already reflect the correct,
fully-reconciled gold label for this document (and every other document).

**One correction made**, scoped narrowly: the RQ4 case-study claim about the
full-139-page read "recovering the correct tier, matching gold" has been
rewritten (in `msri_infographic.html` and here) to reflect the confirmed
result — max-aggregated tier 3 against a reconciled gold of 5, a miss, not a
match. The corrected framing is a genuine finding, not a downgrade: full-page
reading does not rescue this model's judgment on this document, which is a
more specific and more useful fact for the paper's argument (Section 6.5 /
RQ4) than the original "sparse sampling is the whole problem" claim was.

**Provenance:** `casestudy_coca_cola_fullpage.json` is the persisted,
reproducible source for this finding — 139/139 pages, `qwen2.5vl:3b`,
temperature 0.0, same prompt/rubric as the rest of the VLM baseline. Anyone
re-running it should get the same 121/11/7 per-page distribution and tier-3
max, modulo the one manually-recovered page (`page67.jpg`, documented above).
