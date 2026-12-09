---
title: "Structural Complexity Is Not Extraction Difficulty: A Pre-Registered Negative Result for PDF Document Routing"
author: "Riddhiman Sherlekar"
---

# Structural Complexity Is Not Extraction Difficulty: A Pre-Registered Negative Result for PDF Document Routing

**Riddhiman Sherlekar**
Independent Research

---

## Abstract

Document-processing pipelines often route PDFs by how structurally complex they look, assuming that complex layouts are where cheap text extraction fails. We test that assumption. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 PDFs spanning research preprints, reports, medical articles, SEC 10-K filings, product briefs and legal documents (weighted Cohen's κ = 0.56 on first pass, 0.86 after blind re-scoring). Cheap predictors recover this judgment: MSRI (Multimodal Structural Richness Index), a closed-form `pdfplumber` score over text, image and table density, reaches leave-one-out κ = 0.38 (0.34 fully nested), statistically tied with XGBoost (0.33) and a raw layout-box count (0.37); a zero-shot vision-language model (Qwen2.5-VL 3B) is near chance (0.06) and about 280× slower. In a pre-registered experiment we then measure how much text `pdfplumber` loses against a Docling reference conversion. Neither MSRI nor the human tiers predict it. MSRI's Spearman correlation with 4-gram sequence loss is −0.22 (95% CI −0.43 to −0.003, reaching zero after a disclosed markup correction), no better than box count, and the human tiers give ρ = −0.06. The 10-K filings, rated among the most complex, lose 3–7% of their text sequence; arXiv papers lose a median of 51%, largely because on 32 of 47 the extractor drops inter-word spaces, a failure that occurs at every complexity tier. Perceived layout complexity is reliable to annotate and cheap to predict, but it is not extraction difficulty, and routers need a separate signal for the latter.

---

## 1. Introduction

### 1.1 Motivation

The motivating problem behind this work is model routing for document-processing pipelines. Uploading a three-page PDF and asking for a 2,000-word blog post is a different problem — and arguably needs a different class of model — than uploading a 10,000-word document and asking for a one-paragraph email summary. Both requests can be described as "document in, text out," but the two tasks stress a system differently: one needs generation from thin material, the other needs compression of dense material. A common intuition, and the one this project started from, is that the input half can be summarized by **how structurally complex the input document is**: a cheap score computed before any model call that says how much handling a document needs. This paper builds that score, validates it against human judgment, and then tests whether it tells a router what it actually needs to know.

Structural complexity, as we use it here, is not a proxy for how intellectually difficult a document's subject matter is, nor for its length. It is a property of *layout*: how much of what makes a document meaningful lives in its text stream versus in tables, figures, multi-column arrangements, and non-text visual encoding. A PhD-level physics paper in clean single-column prose is structurally simple by this definition, even though its content is hard; a one-page scanned handwritten form is structurally complex, even though its content is trivial. The routing intuition is that this distinction is what matters operationally: a plain-text extractor will handle the physics paper and mangle the scanned form, so a router that can tell them apart in advance avoids both wasting an expensive model on the easy case and silently failing on the hard one. That is true of a document with no text layer at all. For born-digital PDFs, which are most of what pipelines see, it is an assumption, and the paper's main finding is that it fails: in a pre-registered test (Section 6.8), neither our complexity score nor the human tiers predict how much text a cheap extractor loses. The documents people see as most complex, long table-dense financial filings, extract almost perfectly, and the worst losses come from a word-spacing failure that no layout measure can see. Perceived structural complexity and extraction difficulty are different constructs, and a router needs the second.

### 1.2 Research Questions

Rather than build a full routing system in one pass, this paper isolates and validates that single ingredient first. We ask five questions:

- **RQ1 (rubric):** Can trained human annotators reliably *agree* on structural complexity using a defined five-point rubric? We answer this with pairwise inter-rater reliability, measured in two stages.
- **RQ2 (formula):** Can that human judgment be approximated by a transparent, automated formula — one with no learned parameters beyond a small set of empirically-recovered weights? We answer this by evaluating the formula against the human ceiling under honest out-of-sample cross-validation.
- **RQ3 (mechanism):** Which structural features actually drive the human judgment, and does a composite formula earn its added complexity over a one-line baseline (e.g., raw box count)? We answer this with a baseline comparison and three formula-tuning robustness checks.
- **RQ4 (alternatives):** Does a transparent formula with three label-fitted weights and no trained model hold up against the alternatives a routing system could use instead — a supervised model trained on the same raw features, and a zero-shot vision-language model reading the page directly? We answer this by benchmarking MSRI against both under an identical protocol, alongside a direct compute-cost comparison.
- **RQ5 (operational validity):** Does structural complexity, as MSRI or the human tiers measure it, predict how much content a cheap text extractor actually loses? We answer this with a pre-registered comparison of `pdfplumber` output against a Docling reference conversion on all 90 gold-set documents.

### 1.3 Contributions

1. **A rubric and gold set.** A five-tier structural-complexity rubric with a decision tree, worked calibration examples, and documented edge-case rules (partially-scanned documents, foreign-language documents, length-independence), and a 90-document gold set scored against it by two annotators, covering five of the corpus's six document families (no scanned-image documents), with both the first-pass agreement (κ = 0.561) and the agreement after targeted blind re-scoring (κ = 0.863) reported.
2. **A three-way benchmark of cheap predictors.** Under one leave-one-out, quantile-calibrated protocol, we compare a closed-form formula (MSRI, below), five single raw counts, a supervised XGBoost regressor on the same raw features, and a zero-shot vision-language model. The cheap layout-based predictors (formula, box count, table count, XGBoost) are statistically indistinguishable from one another (κ 0.33–0.38) and recover about two-thirds of first-pass human agreement; the small VLM is near chance and does not improve when it reads every page of a long document.
3. **MSRI (Multimodal Structural Richness Index)**: a closed-form, page-level formula combining text, visual, and table density under a layout-fragmentation multiplier and a document-length multiplier, with a document-level (not per-page) override for scanned documents. With three weights fit to the labels and no trained model, MSRI statistically ties a supervised XGBoost model trained on the same raw features (κ 0.38 vs. 0.33), outperforms a zero-shot vision-language model (κ 0.06) while running about 280× faster on the same document, and recovers about two-thirds of first-pass human agreement (Sections 6.3–6.5). It is tied with a raw box count. Its factor decomposition reports whether a document's score comes mainly from text, figures or tables; the one test we ran of whether that split predicts a matching kind of extraction loss was negative. MSRI does not predict extraction loss (Section 6.8). In this paper it also serves as the measuring instrument for that pre-registered test: because it tracks perceived complexity as well as the alternatives we tried, the null result cannot be put down to a weak measure, and the human tiers themselves give the same null result.
4. **A pre-registered negative result** (Section 6.8): neither MSRI, a raw box count, nor the human tiers predict how much text `pdfplumber` loses relative to a Docling reference. MSRI's correlation with loss is, if anything, negative (ρ = −0.22, CI reaching zero after a disclosed artifact correction), because the documents humans see as structurally complex include long, table-dense filings with clean text layers, while the largest losses come from a word-spacing failure in arXiv papers that occurs at every tier. Human-perceived structure and extractor failure are different constructs, and a router that needs the second cannot use the first as a stand-in.
5. **Practical guidance for routing, limited by that result** (Section 7): what a router can take from a perceived-complexity score, namely a cheap description of a document's visible layout whose tiers should be calibrated to a deployment's own documents rather than set by fixed thresholds, and what it cannot take from it, namely an estimate of how much text a cheap extractor will lose, which needs its own direct check.

### 1.4 Scope

This paper deliberately stops short of a full routing system. It does not attempt the routing decision itself — that is the output/task side of the original input/output mismatch, and is left to a planned second paper that will take this paper's metric, together with a separate extraction-difficulty signal, as input features, add a signal for the requested output task, and evaluate whether routing on that pair beats a fixed-model baseline on cost and quality. What this paper does take on, beyond validating the metric against human judgment (RQ1–RQ3), is the question a practitioner asks immediately after seeing the metric works: *why not just use a model instead of a formula?* RQ4 answers that directly, benchmarking MSRI against both a supervised and a zero-shot model-based alternative. This paper's job is narrower than the eventual routing system but broader than a bare metric-validation paper: to establish that perceived structural complexity can be measured automatically, that the resulting number agrees with human judgment, and that a closed-form formula does this as well as the learned alternatives we tested. That claim is about measuring what people see in a layout, not about predicting how a document will behave in an extraction pipeline. RQ5 then tests the assumption the routing motivation rests on, that a structurally complex document is one a cheap extractor will mangle, and finds it does not hold for the extractor we tested.

---

## 2. Related Work

**Readability formulas.** Classic readability metrics such as the Flesch Reading Ease score [Flesch, 1948] quantify how difficult a text is to *read*, from surface features like sentence length and syllable count. These formulas share our goal of a transparent, closed-form scalar, but they measure a different axis: linguistic difficulty of running text, not the layout structure that determines whether an automated system can extract that text at all. A readability formula assumes it already has clean text to score. MSRI scores layout instead, and Section 6.8 shows that layout complexity does not tell us whether that assumption holds.

**LLM/query routing systems.** A separate line of work routes a *request* to one of several candidate LLMs based on predicted response quality or cost, rather than assessing the input document at all. RouteLLM [Ong et al., 2024] learns a router from human preference data that sends each query to a strong or weak model based on predicted quality, and commercial services such as OpenRouter provide a unified API that selects among providers per request, typically by cost, latency, or declared model capability. Cost-aware cascades such as FrugalGPT [Chen et al., 2023] similarly escalate from cheaper to more expensive models based on the query and the cheaper model's answer. All of these operate entirely on the query side of the input/output pair described in Section 1.1: none says anything about how structurally complex the document accompanying a request is, and all would route a three-page memo and a 500-page scanned filing identically if the two queries looked alike. MSRI looks at the other half of the decision, the document side, and is meant to sit alongside a query-side router of this kind, not replace one.

**Document layout analysis.** A substantial body of work trains models to detect and label layout regions — text blocks, tables, figures, headers — from large annotated corpora, e.g., PubLayNet [Zhong et al., 2019], DocBank [Li et al., 2020], DocLayNet [Pfitzmann et al., 2022], and layout-aware pretraining approaches such as LayoutLM [Xu et al., 2020]. These systems solve a more general and more expensive problem (spatial region classification) and are typically evaluated on detection or downstream-task accuracy, not against a human judgment of *how complex* a document is as a single interpretable number. MSRI draws on the same underlying primitives these systems detect (text blocks, tables, images) but combines them into a single transparent score rather than a structured parse, and is validated directly against human-rated complexity rather than region-labeling accuracy.

**Document conversion pipelines.** Open-source PDF-to-text/markdown systems such as Docling [Auer et al., 2024], MinerU [Wang et al., 2024], and Nougat [Blecher et al., 2023] already face the routing question in practice: whether to trust a PDF's text layer, run OCR, or hand a page to a layout or vision model. These systems make that choice internally, by configuration or per-page heuristics, and do not expose or validate a document-level complexity score against human judgment. Our results bear on that choice only indirectly. Section 6.8 shows that a document-level measure of perceived layout complexity does not predict how much text the cheap path loses, so the decision to trust a text layer needs a direct check of the extracted text rather than a layout score.

**Supervised and learned alternatives.** Given hand-labeled structural-complexity scores, a supervised regressor trained directly on raw layout features (page count, word count, table count, and similar) is a natural competitor to a hand-specified formula, and vision-language models now offer a zero-shot alternative that requires no training data at all. Section 6.5 (RQ4) benchmarks MSRI against both. We are not aware of prior work that poses this specific three-way comparison — closed-form formula vs. supervised model vs. zero-shot VLM — for document structural complexity specifically, though the comparison follows the same logic used broadly across NLP to justify a lightweight, interpretable model when it holds up against more expensive alternatives.

**Scanned documents and OCR.** Our scanned-document handling (Section 4.2) only flags when a document needs an OCR or vision step at all. It does not assess scan image quality or predict how well OCR will do on a page; we treat this as a scope boundary (Section 8.2).

**Inter-rater reliability methodology.** We follow standard practice for ordinal annotation tasks: Cohen's κ [Cohen, 1960] as an agreement-beyond-chance statistic, its weighted variant [Cohen, 1968] for ordinal scales where a 1-vs-2 disagreement is less severe than a 1-vs-5 disagreement, and the interpretation bands popularized by Landis and Koch [1977] for describing κ magnitudes in prose. For the continuous score we use Spearman's rank correlation [Spearman, 1904], which avoids the arbitrary binning that comparing a continuous score to five ordinal labels via κ would require.

**Positioning.** MSRI sits between these lines of work: it is closed-form and interpretable like a readability formula, built from layout primitives like document-layout-analysis systems, and validated with the same inter-rater-reliability methodology used to certify human annotation tasks generally — while also, via RQ4, being held to the same bar a learned alternative would have to clear before a practitioner would choose it instead. Its intended use is narrower than any of these: it does not parse a document or certify OCR quality, and it gives a single cheap number for how complex a document's layout looks to a person. Section 6.8 shows that this number does not tell a router how much a given document will resist plain-text extraction; that requires a separate signal.

---

## 3. The Structural Complexity Rubric

Structural complexity is rated on a five-point ordinal scale, defined in full in the project's annotation guide. Table 1 quotes the guide's definition of each tier.

**Table 1. The five-tier structural complexity rubric: tier definitions as given to annotators, quoted from the annotation guide.**

| Tier | Name | Definition given to annotators |
|----|--------------|------------------------------------------------|
| 1 | Flat / Linear | Clean, continuous text with no meaningful layout breaks. Reads like a typed letter or plain essay. A basic text extractor would capture the full content perfectly. |
| 2 | Lightly Segmented | Mostly text-based but with noticeable structural elements — multi-column layouts, a few small graphics, reference sections, or simple data tables. A text extractor would capture most content but might struggle with column order or skip a figure caption. |
| 3 | Moderate Layouts | Structure actively competes with text for space. Multiple graphic elements, dense data tables, or a complex page hierarchy where text, images, and tables are mixed throughout. A text extractor would produce garbled or incomplete output. |
| 4 | High Structural Deficit | The document cannot be read as text at all, or contains large portions that are image-only. Automated extraction would either fail completely or produce near-useless output without OCR or a vision model. |
| 5 | Extreme / Chaotic | The document's primary content is spatial, schematic, or multi-dimensional in a way that cannot be conveyed by text extraction alone. Structure is deeply nested or visually encoded. Even a vision model would need significant effort to parse it correctly. |

The guide introduces the task as rating "how difficult it would be for an automated system to extract and interpret its content", adding that "this is about layout and structure, not about how intellectually difficult the topic is". Each tier also lists visual indicators (for tier 2, a two-column layout, one to three figures, one or two basic tables) and an "ask yourself" question. Annotators were told not to rate subject-matter difficulty, writing quality, or raw length: a 300-page novel in plain prose is a 1, and a one-paragraph quantum-physics correction in clean text is also a 1. The guide provides a seven-step decision tree (e.g., "can you select and copy text from this file? If no, score 4 and stop") to make repeated application of the rubric consistent across annotators, plus a five-document calibration exercise annotators completed before scoring their assigned batch.

**What the human label measures.** The annotation guide puts this definition into practice through extraction. It asks annotators to rate "how difficult it would be for an automated system to extract and interpret" a document's content, and each tier definition includes a prediction about extraction; tier 1, for example, reads "A basic text extractor would capture the full content perfectly" (Table 1 quotes all five). Annotators judged this from the page alone, spending 60 to 90 seconds looking at each document's structure without reading it, and the rubric's criteria are visual: columns, tables, figures, scanned pages and whether text can be selected. The gold label is therefore a visual judgment of expected extraction difficulty, which we call perceived structural complexity. The separation between layout and extraction that this paper reports comes from measurement, not from the instructions: the extraction-loss experiment compares the annotators' expectations, and features that predict them, with the extraction loss we measured. A rubric worded in purely visual terms might yield different labels; we did not test one.

**Documents without a text layer.** Tier 4 covers scans, image files and PDFs whose text cannot be selected. For these documents the cheap path has no text to read, so they form a separate routing regime: a check for an extractable text layer can identify them before any complexity judgment is needed. MSRI's scanned-page flag (Sections 4.2 and 6.7) is one such check, though it has not been tested against human labels. The human-labeled evaluation set contains no document from the scanned-image family and none whose pages are mostly scanned (Section 6.1), so the results in this paper concern PDFs with a usable text layer.

One property of the rubric is worth flagging because it surfaced during annotation rather than during design: the calibration answer key was *revised after* formal annotation, not fixed in advance. Independent annotators, including one scoring twice months apart, rated a 128-page, 132-table annual report a 5 rather than the design-intent 3 — correcting our own initial assumption about where dense financial documents belong on the scale. Default intuitions about tier boundaries (e.g., "132 tables in a familiar-genre document still feels like a 3") can be wrong, and the annotation process itself is where that gets caught.

---

## 4. The MSRI Formula

### 4.1 Page-Level Formula

For each page of a document, we extract three raw counts using `pdfplumber`: word count $w$, visual-element count $v$ (raster images occupying at least 1% of page area, filtering out small decorative/vector artifacts), and table count $b$ (detected via line-based table detection, with a text-alignment fallback for pages with substantial prose but no ruled lines). We additionally count paragraphs $p$ (text blocks separated by a blank line) to form a box count $\mathrm{boxes} = p + b + v$.

These raw counts are normalized into three bounded densities:

$$
\varphi_t = \begin{cases} 1 & w \ge t_{\max} \\ \dfrac{\log(w+1)}{\log(t_{\max}+1)} & w < t_{\max} \end{cases}
\qquad
\psi_v = \min\!\left(1, \dfrac{v}{v_{\max}}\right)
\qquad
\tau_b = \min\!\left(1, \dfrac{b}{b_{\max}}\right)
$$

and combined with a layout-fragmentation multiplier that grows with how many discrete visual "boxes" (paragraphs, tables, figures) a page is broken into:

$$
L = 1 + \log(1 + \mathrm{boxes})
$$

The page-level score is a weighted sum of the three densities, scaled by the fragmentation multiplier:

$$
s_{\text{page}} = \left(w_t \, \varphi_t + w_v \, \psi_v + w_b \, \tau_b\right) \cdot L
$$

### 4.2 Document-Level Aggregation and Scanned-Document Handling

The whole-document score averages the page scores and applies a length multiplier that grows (sub-linearly, via $\log$) with page count $N$, reflecting that a longer document is not proportionally more complex per page but does accumulate more opportunities for structural breaks:

$$
\text{MSRI} = \left(\frac{1}{N}\sum_{p=1}^{N} s_{\text{page}}\right) \cdot \left(1 + \lambda \log N\right)
$$

with $\lambda = 1.5$. Scanned or image-only pages are handled separately from this per-page formula. A page is flagged `is_scanned` if it has fewer than 5 extractable words and contains at least one visual element, rectangle, or vector drawing — a proxy for "this page is a raster image of a document, not machine-readable text." This flag is *tracked but not acted upon at the page level*: an earlier version of the formula applied a per-page ceiling/boost whenever a page was flagged scanned, which meant a single stray low-text page (a cover slide, a lone full-page photo) inside an otherwise ordinary, fully machine-readable multi-page document could silently inflate the *entire document's average*. We confirmed this on real documents in our corpus: two documents human-rated 2 and 3–4 respectively scored 12.98 and 14.06 — near the top of the entire corpus's score range — because of one anomalous page each, not because either document needed OCR. We fixed this by moving the decision to the document level: after all pages are scored on their own honest features, we compute the fraction of pages flagged scanned, and only if that fraction exceeds 0.5 (matching the rubric's own "score based on the dominant portion" edge-case rule) does the document's MSRI get overridden to a fixed value (6.5), with the three factor contributions redistributed proportionally so they still sum to the override for any analysis that decomposes the score. A minority-scanned document (below the 0.5 threshold) is no longer boosted at all; its few genuinely low-text pages contribute their own honest, low per-page scores to the average.

The override value is 6.5. The rubric's default is to rate a dominant-scanned document 4, but on the current scores 6.5 does not map to tier 4: it is above 97% of the 90 evaluation documents, where quantile calibration on this corpus assigns tier 5 (the calibrated boundary into tier 4 is about 3.4, into tier 5 about 4.1, and the median tier-5 document scores 5.1). No dominant-scanned document is in the 90-document human-labeled evaluation set (the corpus's 14 fully scanned documents fall outside it), so this affects no reported result, and neither the override value nor the tier it implies has been checked against human labels. A router should act on the `dominant_scanned` flag itself (Section 7.2), not on the tier the override score calibrates to. We deliberately do not attempt to differentiate *within* the scanned bucket (a simple scanned letter versus a complex scanned form) — `pdfplumber` and text-layer-only heuristics cannot recover structure from raster pixels; doing so would require an actual OCR or vision-model pass over the page image, which we leave as future work rather than approximate here.

### 4.3 Parameters

The locked default parameters, used throughout the evaluation in Section 6, are $t_{\max}=800$ words, $v_{\max}=5$ images, $b_{\max}=3$ tables, and weights $w_t = 0.20$, $w_v = 0.51$, $w_b = 0.30$. The weights were not chosen by hand; Section 5.2 describes how they were originally empirically recovered from the human gold labels, and Section 6.6 reports three robustness checks that re-tested whether the formula could be improved after gold-label reconciliation. MSRI is continuous, bounded below by zero and unbounded above; across our corpus it ranges from approximately 0.6 to 8.7 before the scanned-document override (fixed at 6.5) is applied.

---

## 5. Gold Labels and Evaluation Protocol

### 5.1 A Two-Stage Consensus Gold Label

Three trained annotators (A1, A2, A3) independently scored the corpus using the rubric in Section 3. Pairwise weighted Cohen's κ between the three showed A1 and A2 in moderate agreement (κ = 0.561, 51% exact match, 90% within one tier), while A3 diverged substantially from both (κ = 0.128–0.273). We excluded A3 and built gold from A1 and A2. This exclusion was decided after seeing the agreement numbers, not pre-registered, and it raises the reported ceiling; the honest reading is that the rubric was applied consistently by two of three annotators, and A3's divergence is itself evidence of residual rubric ambiguity (Section 8.2).

Of the 93 documents both A1 and A2 initially scored, 46 (49%) showed at least a one-tier disagreement — too large a fraction to average away without comment. Rather than accept an unresolved, averaged-and-rounded consensus, we ran a **second, independent scoring pass** on exactly those 46 documents: both annotators re-scored each disputed document blind to their own prior score and to the other annotator's score, using the same rubric. This is a targeted, not a wholesale, re-annotation — the 47 documents the annotators already agreed on were left as-is. Of the 46 re-scored documents, 39 came back with a determinate score from both annotators (32 of which now agree, 7 of which still disagree after a second independent look — a residual, reported as an open limitation in Section 8.2) and 7 came back marked unreadable by both annotators (the source file could no longer be located in the shared drive); we retain these 7 in the gold set using their original, pre-re-scoring scores rather than dropping them, since both annotators' original independent judgments still exist and discarding them would silently remove the corpus's few genuinely hard disagreement cases — including a 3-tier gap (4 vs. 1) on one document that is, by a wide margin, the single largest disagreement in the entire corpus.

**Result:** pairwise weighted κ on the resulting 90-document evaluation set (93 documents received a consensus score; 3 could not be matched to a valid feature-extraction record and are excluded, see Section 6.1) rose from 0.561 to **0.863** (95% CI [0.776, 0.930], Spearman ρ = 0.916), "almost perfect" by the Landis–Koch bands. This second number should not be read as a clean inter-rater reliability. Neither annotator saw their own or the other's earlier score during re-scoring, but the re-scored set was by construction the disputed documents, and the agreed documents were never re-scored to check whether they would still agree. Targeted re-scoring therefore can only raise agreement, and part of the rise may be regression to the mean rather than a sharper rubric. We report both numbers throughout: 0.561 as the reliability of a single independent pass, and 0.863 as the agreement of the gold label actually used for evaluation.

The gold label for each document is defined as $\text{gold} = \mathrm{mean}(A1, A2)$, rounded to the nearest integer (half-up) and clamped to [1, 5]; the continuous mean is retained separately for rank-based metrics.

**Table 2. Pairwise inter-rater reliability (weighted Cohen's κ), two-stage protocol.**

| Stage | n | Weighted κ | Spearman ρ | Interpretation |
|---|---|---|---|---|
| Stage 1 — initial independent scoring (A1–A2, non-scanned docs) | 93 | 0.561 | — | Moderate |
| Stage 2 — after targeted independent re-scoring of the 46 disagreements | 90 | **0.863** | **0.916** | Almost perfect (used for gold) |
| A1 – A3 (Stage 1, excluded annotator) | 93 | 0.273 | — | Fair |
| A3 – A2 (Stage 1, excluded annotator) | 94 | 0.128 | — | Poor |

### 5.2 Recovering the Formula's Weights from Human Judgment

Rather than hand-tune $w_t, w_v, w_b$, we recovered them by regressing the gold label against the formula's three per-document factor components. For each document we reconstruct $A_{\text{text}}, A_{\text{vis}}, A_{\text{tab}}$ — the mean per-page $\varphi_t \cdot L$, $\psi_v \cdot L$, $\tau_b \cdot L$ terms scaled by the document-length multiplier — by dividing the formula's reported factor contributions by whatever weights were in effect when they were computed; because the weight cancels out of this reconstruction, $A_{\text{text}}, A_{\text{vis}}, A_{\text{tab}}$ are themselves independent of the currently-locked weights. We fit $\text{gold} \approx a + b_t A_{\text{text}} + b_v A_{\text{vis}} + b_b A_{\text{tab}}$ by least squares and normalized the (clipped-nonnegative) coefficients to sum to 1, recovering relative weights $0.20 / 0.51 / 0.30$ for text/visual/table, which we locked as the formula's default.

**This fit used the same documents the formula is later evaluated on**, scored against an earlier, pre-reconciliation version of their gold labels. The leave-one-out protocol in Section 5.3 holds out each document from the *calibration* step but not from this weight fit, so the locked formula's headline κ = 0.378 is optimistically biased. To measure the size of that bias we re-ran the whole procedure fully nested: for each held-out document, the weights are refit by the same regression on the other 89 documents (against the final gold), then quantile-calibrated on those same 89. This gives **κ = 0.342** (ρ = 0.546), with fold-to-fold weights stable at 0.27 / 0.34 / 0.39 (± 0.02). We report 0.342 as the unbiased estimate of "fit three weights from labels, then calibrate," and 0.378 as the performance of the specific locked formula, which an independent corpus would need to confirm.

### 5.3 Evaluation Metrics and Protocol

We report two metrics against the gold label: **weighted Cohen's κ**, comparing calibrated integer predictions to the integer gold, and **Spearman's ρ**, comparing the continuous score directly to the continuous gold mean without any binning. All reported numbers use **leave-one-out cross-validation (LOO)**: any calibration fit on the full dataset and then scored on that same data is optimistically biased, so every calibration step below is refit with one document held out, predicted, and rotated through the full set.

A second, less obvious methodological choice mattered nearly as much as LOO itself: how the continuous MSRI score is mapped onto the discrete 1–5 gold scale for κ. A naive linear least-squares mapping (**Model A**: $\text{gold} \approx a + b \cdot \text{MSRI}$) shrinks predictions toward the mean, which — combined with a five-point scale where most documents cluster in the middle tiers — collapses most predictions to tier 3 and produces artificially low κ. We instead use **quantile (rank) calibration** (**Model C**): each held-out document's score is placed at its percentile rank within the training scores, and mapped to the integer label such that the predicted label frequencies reproduce the training gold's label frequencies. This preserves the full 1–5 spread instead of regressing it toward the center, and is the calibration method used for every headline number in Section 6. It is also the calibration method a production deployment should reuse (Section 7.3) — a small labeled seed set from the target document population, not a universal fixed score cutoff. Note what this implies: although MSRI involves no model training, mapping its score to tiers requires labeled examples, exactly as for the supervised baseline. MSRI, the single-count baselines, and XGBoost all receive this same label-fitted calibration; only the VLM baseline (Section 6.5) emits tiers directly without it.

We additionally report 95% confidence intervals via a nonparametric percentile bootstrap (Efron, 1979): we resample the evaluation documents with replacement 2,000 times and recompute the full LOO quantile-calibration pipeline (and, separately, the human-ceiling κ/ρ) on each resample, taking the 2.5th/97.5th percentiles of the resulting distributions as the interval.

---

## 6. Experiments

### 6.1 Dataset

The corpus contains 110 documents spanning six families, chosen to cover a wide range of structural complexity rather than a single genre (the human-labeled evaluation set covers all but the scanned-image family): arXiv preprints (single- and double-column research papers with figures, equations, and reference lists), medical/clinical research articles and short commentaries, product briefs and technical data sheets, SEC 10-K filings and annual reports (dense multi-page financial tables), legal/municipal documents (bylaws and affidavits), scanned images (photographed forms, letters, and a handwritten form), and a small set of miscellaneous documents (a financial report, a pitch-deck guideline, a sample-tables reference PDF, patent exhibits, and a newsletter guide). Ninety-three of these 110 documents received a consensus gold label from A1 and A2 under the two-stage protocol in Section 5.1. Of those 93, 90 joined successfully with automated feature extraction and form the final evaluation set used throughout Sections 6.2–6.8; the remaining 3 are excluded due to a filename-matching mismatch between the human-scoring records and the automated pipeline's output, a pre-existing data-quality gap we report rather than paper over (two further such mismatches, affecting documents restored under the Section 5.1 protocol, were caught and corrected during this evaluation). Gold labels on the 90-document evaluation set are not uniformly distributed across tiers (tier 1: 5 docs, tier 2: 15, tier 3: 21, tier 4: 23, tier 5: 26), reflecting the corpus's intentional skew toward structurally non-trivial documents.

### 6.2 RQ1 — Can Humans Reliably Agree on Structural Complexity?

Table 2 answers this in two parts. Under an initial, single-pass independent scoring, two of three annotators reached moderate agreement (κ = 0.561) — a real, above-chance signal but well short of "almost perfect." A targeted second independent pass, applied only to the documents where the first pass disagreed, raised pairwise agreement on the full evaluation set to κ = 0.863. For the reasons given in Section 5.1, we treat that rise as evidence that many first-pass disagreements were not stable judgments, not as proof that the rubric yields near-perfect reliability. The answer to RQ1 is therefore a qualified yes: two annotators reach moderate agreement in one pass and converge on most disputed cases when asked again blind, but 7 documents still disagree after a second look (Section 8.2), and a third annotator agreed poorly with both (κ = 0.128–0.273).

### 6.3 RQ2 — Can the Formula Approximate Human Judgment?

Table 3 reports the human ceiling and three calibration variants of MSRI, all under LOO on the 90-document evaluation set.

**Table 3. MSRI vs. human gold, leave-one-out, locked weights ($w_t=0.20, w_v=0.51, w_b=0.30$). 95% CIs via 2,000-resample percentile bootstrap.**

| | Weighted κ | 95% CI | Spearman ρ | % of κ-ceiling |
|---|---|---|---|---|
| **Human, after targeted re-scoring** (A1–A2, gold) | 0.863 | [0.78, 0.93] | 0.916 | 100% |
| Human, first independent pass (A1–A2) | 0.561 | — | — | 65% |
| Raw score (rank only, uncalibrated) | — | — | 0.592 | — |
| Model A: linear scale calibration | 0.278 | — | 0.578 | 32% |
| Model B: linear re-weighted factors | 0.288 | — | 0.571 | 33% |
| **Model C: quantile calibration** (locked weights) | **0.378** | **[0.24, 0.51]** | **0.549** | **44%** |
| Model D: weights refit inside each fold + quantile calibration (fully nested) | 0.342 | — | 0.546 | 40% |

The formula recovers real signal: κ = 0.378 is well above zero, and its confidence interval sits clearly below the gold label's agreement interval [0.78, 0.93], so the formula is well short of the re-scored human agreement (44%). Measured against a single independent human pass (κ = 0.561), which is the fairer comparison for a system that also scores each document once, it recovers about two-thirds (67%; 61% for the fully nested Model D). Two further points. The fully nested estimate (Model D, Section 5.2) is 0.036 lower than the locked formula, which is the expected direction for a weight fit that saw the evaluation documents, and within the bootstrap noise. And calibration method alone moves κ from 0.278 to 0.378 with no change to the formula: rank correlation is barely affected, but a linear mapping shrinks predictions toward the middle tier, which costs the discrete κ metric specifically. Comparisons in this paper are only meaningful when every method uses the same calibration.

### 6.4 RQ3 — Does the Composite Formula Earn Its Complexity, and What Drives It?

**Baseline comparison.** A fair objection to any composite formula is that a single raw structural count might do just as well. We tested five single-feature baselines — page count, word count, image count, table count, and box count (paragraphs + tables + visuals) — under the identical LOO quantile-calibration protocol used for the full formula, on the same 90-document set (Table 4).

**Table 4. Composite formula vs. single-feature baselines, same protocol as Table 3.**

| Score | Weighted κ | Spearman ρ | % of ceiling |
|---|---|---|---|
| **MSRI (full composite formula)** | **0.378** | **0.549** | **43.8%** |
| box count (paragraphs + tables + visuals) | 0.369 | 0.557 | 42.7% |
| table count | 0.363 | 0.572 | 42.1% |
| page count | 0.317 | 0.487 | 36.8% |
| word count | 0.316 | 0.456 | 36.6% |
| image/visual count | 0.164 | 0.269 | 19.0% |

The composite formula and the best single count, box count, are tied: 0.378 vs. 0.369 κ, a gap far inside the formula's bootstrap CI half-width (about 0.14), and box count has the slightly *higher* Spearman ρ (0.557 vs. 0.549), as does table count (0.572). Against the fully nested formula estimate (0.342, Table 3), box count and table count are both ahead. On accuracy alone, a router could count paragraphs, tables, and images per document and do as well as MSRI on this corpus. Only the weaker single counts are clearly worse: page and word count (κ ≈ 0.32) and especially image count alone (κ = 0.164).

We do not think this makes the formula pointless, but its case has to rest on something other than κ. A box count is one undifferentiated number; it cannot say whether a document's complexity comes from tables, from figures, or from a missing text layer, and those call for different pipeline steps (Section 7.2). MSRI's factor decomposition and its document-level scanned override provide exactly that, at no extra cost. Whether the decomposition actually routes documents better than the tier alone is a downstream question this paper does not test (Section 8.2).

**Which factor drives the result.** The locked weights put the most weight on visual density (51%, vs. text 20% / tables 30%), but refitting against the final gold shifts weight toward tables (0.27 / 0.34 / 0.39), consistent with table count being the strongest single feature by Spearman ρ and with XGBoost's feature importances (Section 6.5). The evidence favors table and fragmentation signals over raster-image count, which is the weakest single feature.

### 6.5 RQ4 — How Does MSRI Compare to a Supervised Model and a Vision-Language Model?

Section 1.4 frames the practical question a routing system builder actually has: given that MSRI works, why not just train a model, or use a vision-language model directly? We benchmark against both.

**Supervised baseline.** We trained an XGBoost regressor (Chen & Guestrin, 2016) via leave-one-out cross-validation on eight raw `pdfplumber`-extracted features (page count, word count, visual count, table count, box count, average layout multiplier, scanned-page fraction, and a dominant-scanned flag) — deliberately excluding MSRI's own `overall_msri` output and factor contributions, so the model cannot simply learn to reproduce the formula's own weights. Under the identical LOO quantile-calibration protocol, XGBoost reaches κ = 0.332 (Spearman ρ = 0.530, 38.5% of ceiling) — inside MSRI's own bootstrap noise band (κ = 0.378, 95% CI [0.24, 0.51]), a **statistical tie**, not a loss for either side. The model's own feature importances (`total_boxes`, then `total_tables`, then the layout multiplier) point at the same underlying signal MSRI's fragmentation term $L$ is built to capture.

**Vision-language-model baseline.** We ran a zero-shot VLM baseline (Qwen2.5-VL 3B; Bai et al., 2025, via a local Ollama deployment, three pages per document sampled evenly across the page range) as a fourth independent "annotator," shown the same rubric used by the human annotators and asked to emit a 1–5 label directly, with no calibration or fitting of any kind. The VLM reaches κ = 0.057 (Spearman ρ = 0.224, n = 87 of 90 documents scored) — near chance, and far below both MSRI and XGBoost. Its predicted-tier distribution is skewed low (a majority of predictions land at tier 1) against a gold distribution skewed toward tiers 3–5, so it systematically underestimates complexity rather than being randomly wrong.

Two caveats make this a weak-baseline result, not a verdict on VLMs. First, the VLM is the only method not given label-fitted calibration, so part of its κ deficit is miscalibration that a quantile mapping would partly remove; Spearman ρ, which is unaffected by any monotone calibration, is the fairer comparison, and there the gap is still large (0.224 vs. 0.549). Second, a 3B-parameter model on commodity hardware is the cheapest VLM a router could plausibly run, not the strongest; a frontier VLM may do much better, at a per-call cost (Section 7.1).

**Does reading more pages help?** To check whether three sampled pages were simply too few, we ran the same model on every page of one long document, `10k-coca-cola-2025.pdf` (139 pages, gold tier 5: both annotators independently re-scored it 5). The per-page predictions were 121 × tier 1, 11 × tier 2, 7 × tier 3, and none at tier 4 or 5, so the max-aggregated prediction is tier 3: a miss by two tiers, even with every page read. On this document the model's per-page ratings never reach what two annotators assigned to the whole document. That suggests the human judgment depends on document-level properties (e.g., 100+ pages of interlocking financial tables) that a page-at-a-time VLM does not see, though one document cannot establish this in general.

**Table 5. MSRI vs. supervised and zero-shot alternatives, same evaluation set and protocol.**

| Method | Weighted κ | Spearman ρ | % of ceiling | Labels needed for | Time for the 139-page 10-K |
|---|---|---|---|---|---|
| **MSRI (closed-form formula)** | **0.378** | **0.549** | **43.8%** | 3 weights + tier calibration | **11.8 s** |
| MSRI, weights refit inside CV (Model D) | 0.342 | 0.546 | 39.6% | 3 weights + tier calibration | 11.8 s |
| Box count (single raw feature) | 0.369 | 0.557 | 42.7% | tier calibration | ≈ 11.8 s (same extraction) |
| XGBoost (supervised, LOO) | 0.332 | 0.530 | 38.5% | model training + tier calibration | ≈ 11.8 s (same extraction) |
| Qwen2.5-VL 3B (zero-shot, 3-page sample) | 0.057 | 0.224 | 6.6% | none | ≈ 45 s (median per document) |
| Qwen2.5-VL 3B (zero-shot, all 139 pages) | tier 3 vs. gold 5 (miss) | — | — | none | 55.4 min (measured) |

**Compute cost.** On the same 139-page document, MSRI's full page-parallel feature extraction and scoring completes in 11.76 seconds. The local VLM, limited to one page per call by its context window, took 55.4 minutes to read all 139 pages sequentially (about 24 s per page), roughly **280×** slower. Box count and XGBoost use the same `pdfplumber` extraction, so they cost about the same as MSRI; the cost argument separates cheap layout features from VLMs, not MSRI from the other cheap predictors. VLM cost scales linearly with page count with no batching on commodity hardware, so the gap widens on long documents. We also attempted a cloud-hosted VLM (Groq, a Qwen3-class vision model) as a faster alternative; this is reported as a reliability data point rather than an accuracy comparison in Section 7.1, since the run hit a hard account-level token quota after scoring only 17 documents.

**Summary.** The cheap layout-based predictors (MSRI, box count, table count, XGBoost) form one statistically indistinguishable group at κ ≈ 0.33–0.38. A small zero-shot VLM is far below that group and roughly 280× slower on a long document, and reading every page did not fix its miss on the one document we tested. Within the cheap group, MSRI needs no trained model to host and is fully interpretable, but it still needs labels for its weights and its tier calibration, and its accuracy is not better than a single box count. Its practical advantage is the factor decomposition (Section 7.2), not higher agreement.

### 6.6 Robustness: Formula Weights, Table Cap, and the Visual Factor

We ran three checks on whether the locked formula could be improved. None produced a difference outside the bootstrap noise band.

**Re-derived weights.** Refitting the weights against the final gold inside each fold (Section 5.2, Model D) gives 0.27 / 0.34 / 0.39, stable to ± 0.02 across folds, and κ = 0.342 vs. the locked formula's 0.378. The refit vector consistently moves weight from visuals to tables, but the κ difference is within noise and partly reflects the locked weights' advantage of having been fit on these documents.

**Higher table-density cap.** We tested whether $b_{\max}=3$ clips the table-density term too early on table-dense documents (a substantial fraction of the corpus has 10 or more tables). Reprocessing the corpus with $b_{\max}=8$ gives κ = 0.389, vs. 0.378: a difference of +0.011, well within noise. We keep the simpler default.

**Visual-signal enrichment.** `pdfplumber`'s image counter misses vector graphics (lines, curves, rectangles), which make up many charts and diagrams. Each vector-graphic signal correlates with gold after controlling for document length (partial Spearman ρ = 0.18–0.34, largest for lines per page). Adding a lines-per-page term on top of the formula lifts LOO κ from 0.378 to 0.413 (48% of ceiling). This is inside the noise band and the added term's weight was not refit under nested cross-validation, so we do not adopt it, but it is the most promising lead for future work (Section 9).

**Stability.** These checks are sensitive to which documents are in the evaluation set: during development, adding 7 hard, previously-unresolved documents (including the corpus's single largest annotator disagreement) to the evaluation set changed the sign of two of the three differences above. At n = 90, differences of a few hundredths of κ should not be read as directional.

### 6.7 Robustness: The Scanned-Document Heuristic

The scanned-document handling described in Section 4.2 exists to force a high complexity score whenever a document needs an OCR step, since `pdfplumber` cannot assess structure inside a raster scan regardless of how visually simple or complex the underlying content looks to a human. Checked directly against real output, an earlier version of this logic did not do what it was designed to do: 14 of 17 documents flagged scanned produced the *exact same* score (a flat 3.3979, mid-scale — not even reaching the rubric's tier-4 default for scanned content), because the per-page override floored the box count to a constant that swallowed whatever real signal the page contained. Worse, because the override was applied per page rather than per document, a single anomalous low-text page inside an otherwise ordinary document could silently contaminate that document's entire average — confirmed on two real, non-scanned documents in our human-rated set that scored 12.98 and 14.06 despite human ratings of 2 and 3–4 respectively. We fixed this by moving the override to a document-level decision (Section 4.2) and re-ran the formula on the full corpus. That re-run checks that the logic behaves as designed; it does not validate the override against human judgment, because no dominant-scanned document is in the human-labeled evaluation set. This fix is unaffected by the gold-label reconciliation in Section 5.1, since it concerns the formula's own internal logic rather than the gold labels it is scored against.

### 6.8 RQ5 — Does MSRI Predict Extraction Loss?

The routing motivation in Section 1.1 assumes that a structurally complex document is one a cheap text extractor will mangle. RQ1–RQ4 measure agreement with human tiers, not that. RQ5 tests the assumption directly. The loss metrics, predictors, primary test, sensitivity set and reference-acceptance rule were fixed and committed to a private development repository (commit `5209485`, dated 2026-12-05) before any loss value was computed; the released repository includes the same configuration file and lists its SHA-256 hash (Reproducibility Statement).

**Reference validation.** As pre-registered, one human checker compared Docling's output with the rendered page on 30 sampled pages (two pages from each of three documents per gold tier, with both partly-scanned documents and at least three table-heavy documents forced in). The reference is accepted if at least 24 pages are rated *usable* or *minor*. It was: 21 usable, 6 minor, 3 unusable (27/30; at least 5 of 6 pages acceptable in every tier). All three unusable pages are dominated by images (an aircraft brochure page, a product-brief cover, a figure page in a partly scanned paper): Docling replaces an image with a placeholder and transcribes no text inside it. Two pages were flagged for a missing first paragraph; in both, the paragraph continues from the previous page, and Docling assigns the whole paragraph to the page where it starts (we verified the text is present there). Because loss is computed over the whole document, this does not affect any result. The checker also reported that tables were recovered almost perfectly, though sometimes placed differently on the page than in the source.

**Setup.** For each of the 90 gold-set documents we compare the plain text `pdfplumber` returns (`extract_text()` with default settings, from the same library MSRI reads its features from) against a reference conversion by Docling (OCR on, TableFormer in accurate mode). Both are Unicode-normalized, lowercased, and stripped of markdown syntax and punctuation (Docling's HTML escapes and placeholders were not removed in the pre-registered metric; see below). *Sequence loss* is 1 minus the multiset recall of the reference's word 4-grams in the cheap output; it rises when words are missing, wrong, or out of order. We split it into *text loss* (1 minus unigram recall: words missing or wrong) and *order loss* (the remainder). *Table-row loss* is the share of the reference's table rows with at least two non-empty cells whose tokens do not appear, in order, on a single line of the cheap output; 56 documents have such tables. The primary test is Spearman ρ between MSRI and sequence loss on all 90 documents, with a 2,000-replicate bootstrap CI, and a paired bootstrap of the ρ difference between MSRI and raw box count. A sensitivity set drops the two documents with at least 10% scanned pages. Docling converted all 90 documents without error (2,738 pages).

**Primary result: no positive relationship; the point estimate is negative.** MSRI correlates negatively with sequence loss (ρ = −0.22, 95% CI [−0.43, −0.003], n = 90): documents MSRI rates more complex lost, if anything, slightly *less* text. The upper end of that interval is fragile (see the artifact analysis below), so we do not claim the relationship is reliably negative, only that it is not positive. Box count is no better (MSRI − box count Δρ = +0.06, CI [−0.05, 0.17]), and the sensitivity set gives the same picture (ρ = −0.24, CI [−0.44, −0.02], n = 88). Treating the task as flagging the above-median-loss half of the corpus, MSRI's ROC AUC is 0.38, below chance.

**Table 6. Spearman ρ between each predictor and extraction loss (n = 90; 56 for table-row loss; 87 for the VLM). Exploratory except the MSRI × sequence-loss cell.**

| Predictor | Sequence loss | Text loss | Order loss | Table-row loss |
|---|---|---|---|---|
| MSRI | **−0.22** [−0.43, −0.003] | 0.01 | −0.27 | −0.24 |
| Total layout boxes | −0.28 | −0.04 | −0.40 | −0.32 |
| Total tables | −0.26 | −0.02 | −0.40 | −0.30 |
| Page count | −0.31 | −0.07 | −0.48 | −0.34 |
| Word count | −0.31 | −0.10 | −0.33 | −0.30 |
| Table share (MSRI factor) | −0.06 | 0.12 | −0.25 | 0.03 |
| Human gold tier (mean) | −0.06 | 0.00 | −0.08 | −0.22 |
| VLM tier | −0.11 | −0.01 | −0.09 | 0.04 |

Two patterns stand out. First, no predictor of *human-judged* complexity predicts *text* loss (all |ρ| ≤ 0.12), and the human tiers themselves predict none of the loss measures reliably. Because the guide asked annotators to anticipate extraction difficulty (Section 3), this is also a test of visual judgments of extraction difficulty, and those judgments did not predict measured loss. Second, every size-linked predictor is negatively correlated with order loss: longer documents lose less of their word sequence. The factor decomposition does not rescue the result either: MSRI's table share is unrelated to table-row loss once overall MSRI is controlled for (partial ρ = 0.06).

**Where the loss is.** Median sequence loss is 0.05 for the ten 10-K filings and 0.09 for the four legal documents, but 0.51 for the 47 arXiv papers. Inspecting the highest-loss documents shows why: on 32 of the 47 arXiv papers (defined as more than 2% of normalized tokens being 20 or more characters long; the count is sensitive to this rule), `pdfplumber`'s default text extraction drops the spaces between words, so a sentence comes out as one long token ("whilegenerativeartificialintelligence…"). This is genuine loss: a retrieval or summarization pipeline fed that text would be badly degraded. But it is a property of how a PDF encodes glyph spacing, not of its layout: the affected papers span every human tier (1 to 5, median 4) and are uncorrelated with MSRI (ρ = 0.08 between MSRI and the share of run-together tokens), so no layout-based score could flag them. Meanwhile the long, table-dense filings that humans and MSRI rate as complex are born-digital documents with clean text layers: `pdfplumber` recovers 93–98% of each 10-K's 4-gram sequence. In an exploratory analysis (not pre-registered) excluding the 32 affected papers, the correlation is *more* negative (ρ = −0.45, CI [−0.69, −0.17], n = 58), so the word-spacing failure does not explain the result by itself.

**Disclosed post-hoc correction: reference-markup artifacts.** The final code review found that Docling's markdown carries text the cheap extractor never produces: HTML escapes (`&amp;` becomes the token "amp"; 1,038 occurrences in 54 documents), placeholders (`<!-- image -->`, 831 in 79 documents; `<!-- formula-not-decoded -->`, 510 in 23), and link URLs. The pre-registered metric counts each of these as lost text, and in table-row loss a merged cell that Docling repeats across columns (17% of qualifying rows) makes a fully recovered row count as lost. Re-running the same tests with these artifacts removed (`extraction_loss/deviation.py`; not pre-registered) gives ρ = −0.21, 95% CI [−0.41, +0.01] for MSRI against sequence loss; MSRI − box count Δρ = +0.05 [−0.06, +0.15]; ρ = −0.22 [−0.42, −0.004] on the sensitivity set; and MSRI against table-row loss ρ = −0.29. The conclusion does not change (no predictor of perceived complexity predicts loss, and MSRI is no better than box count), but whether the correlation is reliably *negative* depends on this artifact handling, so we report it as non-positive rather than reversed.

**Interpretation.** On this corpus, with this extractor, structural complexity as humans perceive it, and as cheap layout counts predict it, is not a proxy for extraction failure. The two are distinct constructs: one is about how much structure a reader sees on the page; the other is about how faithfully a PDF's text layer encodes its content. The scope of this negative result is bounded: it concerns one cheap extractor, one reference, and loss of *text*, not loss of table structure or of content that lives only in images (Section 8.2).

---

## 7. Using MSRI in a Routing Pipeline

Sections 1–6 establish that MSRI is an imperfect but real proxy for human-judged structural complexity, tied with the other cheap predictors and well ahead of a small VLM, and that it does *not* predict how much text a cheap extractor loses (Section 6.8). This section addresses what a routing system can still do with the number given both results. The mapping below is a design proposal, not a measured result; read in light of RQ5, it describes which handling a document's *visible structure* calls for, and it must be paired with a direct check on extraction quality before any document is trusted to a text-only pipeline.

### 7.1 Why compute this instead of just running the document through and seeing what happens

Skipping the pre-check produces two distinct failure modes, not one.

**Silent failure.** Running a cheap text-extraction pipeline against a document that turns out to be a scan, a handwritten form, or dominated by nested tables does not usually crash — it produces output that looks like a normal response and is quietly wrong. Nothing downstream flags this, because nothing downstream is looking. A pre-flight check is meant to catch this *before* the model call. RQ5 shows that a layout-complexity score is not that check: the worst silent failures in our corpus came from documents whose layout tier gave no warning (Section 6.8). The extraction output itself has to be inspected, for example for the run-together tokens that marked those failures, which costs no more than computing MSRI.

**Wasted spend.** Running an expensive vision-capable multimodal model against a flat, single-column memo works, but at higher latency and cost than a document that plain-text extraction handles perfectly needed. At scale, defaulting every document to the most capable (and most expensive) pipeline is a real, ongoing cost; defaulting every document to the cheapest pipeline produces the first failure mode instead.

A pre-flight check can avoid both failure modes, but RQ5 shows it has to test the extracted text, not the layout. Layout scoring and a text check both run on the same cheap `pdfplumber` pass: computing MSRI over our 110-document corpus (median 10 pages per document) took a median of 0.8 seconds per document, a mean of 2.1 seconds (pulled up by a handful of long filings), and a 90th-percentile of 5.9 seconds — pure CPU-bound PDF parsing, with no model call and no network round-trip. A router pays this once per document, up front, to avoid guessing which pipeline to use and paying for a retry, an escalation, or an undetected bad answer instead.

A model-based pre-check carries its own operational risk that a formula does not. In the course of building the RQ4 comparison (Section 6.5), we attempted a cloud-hosted VLM as a faster alternative to the local model. The run hit a hard 200,000-token daily account cap early in the corpus (of 53 documents attempted, 17 succeeded and 36 failed on rate limits; the rest were never attempted), despite each individual call completing in only a few seconds. A pre-flight check that can itself run out of quota mid-corpus is a liability a routing system has to plan around — retries, fallback providers, budget monitoring — none of which apply to a formula that runs locally with no external dependency. We report this as a concrete illustration of operational fragility, not as an accuracy result (the 17-document sample is too small and non-random to support a kappa estimate).

### 7.2 The score decomposes into *what kind* of complexity, not just how much

MSRI is not only a scalar. The formula's factor contributions (Section 4.1) decompose the score into text, visual, and table shares, and that decomposition is itself actionable in a way the single number is not:

- A document whose score is dominated by the **table** factor needs table-preserving extraction (e.g., markdown table conversion, cell-aware chunking) even if its overall score is only moderate — losing table structure loses the document's actual content, regardless of how "complex" the score says it is overall.
- A document dominated by the **visual** factor may need a vision-capable model even though its text layer is perfectly readable — for example, a document whose meaning depends on reading a chart, not on the caption next to it.
- A document flagged `dominant_scanned` needs OCR or vision-model processing unconditionally, regardless of its numeric score, because that flag exists specifically to signal "the per-page density formula cannot see this document's real content at all."

A router that only reads the scalar misses this. The decomposition is what turns "how complex" into "complex in what way," which is the part that actually determines which pipeline component to invoke. It is also what distinguishes MSRI from a raw box count, which matches its accuracy (Section 6.4) but cannot say which kind of handling is needed. The one direct test we ran is not encouraging: the table factor's share does not predict table-row loss once overall MSRI is controlled for (partial ρ = 0.06, Section 6.8). The mapping above is a design proposal, not a measured result.

### 7.3 Calibrate tiers to the target document population — do not hard-code fixed thresholds

It would be convenient to hard-code fixed MSRI cutoffs (e.g., "below 3 is tier 1–2, above 6 is tier 4–5") directly into a router. Our own data shows why that would be a mistake: raw MSRI score is not perfectly monotonic with human-judged tier — documents at the same numeric score can carry different gold tiers depending on document family. A fixed cutoff tuned to this corpus would misroute documents in a different corpus, and a fixed cutoff tuned to no corpus at all is just a guess.

This is precisely why Section 5.3 uses quantile (rank) calibration rather than a fixed scale: a document's *tier* is best determined by its percentile rank within a reference population, not by an absolute score value. In practice this means a production deployment should score a small labeled seed set of its own representative documents once, and use that to calibrate percentile cutoffs for its own tier assignments — the same cheap, one-time procedure used to produce Table 3, not a universal constant copied from this paper.

### 7.4 A worked routing table

With that caveat in place, Table 7 gives the qualitative mapping from rubric tier to recommended handling that a calibrated MSRI score should drive.

**Table 7. Recommended pipeline handling by structural-complexity tier.**

| Tier | What the router should infer | Recommended handling |
|---|---|---|
| 1 — Flat / Linear | No layout to lose; RQ5 found text loss at every tier, so the extracted text still needs a check | Plain text extraction; smallest capable model; minimal prompt overhead |
| 2 — Lightly Segmented | Minor structure (columns, small figures); extraction may drop a caption or reorder columns | Standard extraction plus a light reading-order correction pass; mid-tier model |
| 3 — Moderate Layouts | Tables and figures carry real content that a flat text stream may not preserve as structure (RQ5 found no higher *text* loss at this tier) | Table-aware extraction (e.g. table-to-markdown) before the model call; a model with stronger structured-data handling or enough context to hold table and narrative together |
| 4 — High Structural Deficit (`dominant_scanned`) | Text layer is unreliable or absent; the formula cannot see real content (follows the rubric; no dominant-scanned document is in the human-labeled set) | OCR or a vision-capable multimodal model is mandatory; a text-only pipeline will silently fail |
| 5 — Extreme / Chaotic | Content is spatial or schematic; OCR text alone won't reconstruct meaning | Vision-model pass at minimum; likely needs multiple passes or human-in-the-loop review |

Combined with Section 7.2, a document that lands in tier 3 driven mainly by its table factor and a document that lands in tier 3 driven mainly by its visual factor should not necessarily get the same treatment — the tier says how much handling is needed, the factor breakdown says what kind.

### 7.5 What this does not do

MSRI measures only the input side of the original mismatch. It says nothing about what the requested output is. A tier-5 document paired with a one-line "does this look like a blueprint?" request does not need the same model as the same tier-5 document paired with a request to redraw the schematic in a different format. Combining this input signal with an output-task signal into an actual routing decision — and evaluating whether that combination beats a fixed-model baseline on cost and quality — is the subject of a planned second paper, not this one. What this paper establishes is that human-perceived structural complexity can be measured cheaply and automatically, with a documented relationship to human judgment, held up against the model-based alternatives a practitioner would otherwise reach for. It also establishes that this quantity is not, on its own, the input-side signal a router needs, because it does not predict extraction loss (Section 6.8).

---

## 8. Discussion

### 8.1 Interpretation

Sections 6 and 7 support a bounded claim. Structural complexity, as defined here, is a construct two annotators agree on moderately in one pass and converge on further when disputed cases are re-scored blind (RQ1). Cheap features extracted from a PDF's text layer recover about two-thirds of single-pass human agreement (RQ2). A composite formula is no more accurate than counting layout boxes or tables, and its case rests on interpretability and its factor decomposition rather than on κ (RQ3). A supervised model on the same features does no better, and a small zero-shot VLM does far worse at far higher cost (RQ4). But the construct does not do the job the routing motivation assigned it: neither MSRI nor the human tiers predict how much text a cheap extractor loses, and MSRI's point estimate even runs the wrong way (RQ5). The most useful reading of the paper is therefore a separation of two things often treated as one. *Perceived structural complexity* (how much structure a reader sees) is reliable to annotate and cheap to predict. *Extraction difficulty* (how faithfully a PDF's text layer encodes its content) is what a router needs, and it depends on properties, such as glyph spacing, that layout features do not see.

### 8.2 Limitations

Table 8 collects every exclusion, correction and data issue in the study, with its size and its effect on the results; the list after it discusses each limitation in more detail.

**Table 8. Exclusions, corrections and data issues. "Where" gives the section that reports each one.**

| Issue | Size | Handling and effect on results | Where |
|------------------------------|--------------------|----------------------------------------------|---------|
| Annotator A3 excluded after agreement was computed | 1 of 3 annotators (κ 0.128 and 0.273 with the others) | Gold label uses A1 and A2 only | 5.1 |
| Re-scoring limited to disputed documents | 46 of 93 documents | Agreement rises from 0.561 to 0.863, which overstates reliability; 0.561 is reported as single-pass reliability | 5.1 |
| Source file lost before re-scoring | 7 documents | Original scores kept | 5.1 |
| Disagreement after re-scoring | 7 documents | The two scores are averaged | 5.1 |
| Consensus label with no feature record | 3 of 93 documents | Excluded, leaving n = 90 | 5.1 |
| Rubric wording refers to extraction | All five tiers | Label read as a visual judgment of expected extraction difficulty | 3 |
| No mostly scanned documents | 0 in the evaluation set | Results cover PDFs with a usable text layer only; the scanned override is untested | 6.1, 6.7 |
| Partly scanned documents | 2 with at least 10% scanned pages | Excluded in the sensitivity set; ρ = −0.24 without them | 6.8 |
| Formula weights fit on the evaluation documents | 3 weights | Fully nested κ = 0.342 reported alongside 0.378 | 5.2, 6.3 |
| VLM did not score every document | 3 of 90 documents | VLM results use n = 87 | 6.5 |
| Reference checked by one checker | 30 pages | 27 of 30 acceptable; agreement on the check cannot be reported | 6.8 |
| Docling timeout not enforced | 1 document (197 pages, 59 minutes) | Output complete and used | 8.2 |
| Empty reference pages | 24 pages in 6 documents | Slightly understates those documents' loss | 8.2 |
| Reference markup counted as loss | Escapes in 54 documents, placeholders in 79 | Post hoc correction gives ρ = −0.21 [−0.41, +0.01]; result described as non-positive | 6.8 |
| Word-spacing count depends on a threshold | 32 of 47 arXiv papers | Rule: more than 2% of tokens 20 or more characters long | 6.8 |

- **RQ5 covers one extractor, one reference, and text only.** The negative result is for `pdfplumber`'s default `extract_text()` against Docling. Another cheap extractor with different word-spacing behavior could produce a different loss profile, though the negative correlation persists after removing the documents with the spacing failure. The loss metrics count recovered *words*: a table whose cells all appear but lose their row-column structure, and text that lives only inside charts or images (which neither extractor transcribes) are not measured. In the pre-registered metric, Docling's `<!-- image -->` placeholder is itself counted as one lost word per image; the artifact analysis in Section 6.8 removes it. RQ5 therefore does not rule out that MSRI predicts loss of *structure*, or downstream answer quality, which we did not measure.
- **The RQ5 reference is a model, validated on a sample by one checker.** Docling's output passed a human check on 30 sampled pages (27 acceptable), not on every page, and by a single checker, so we cannot report agreement on the check itself. Text inside images is missing from both the reference and the cheap output, so RQ5 says nothing about image-borne content. Docling also did not enforce its configured 30-minute per-document timeout (one 197-page filing took 59 minutes); its output was complete and is used, and we report this as a deviation from the pre-registered options. Twenty-four reference pages across six documents are empty. Seventeen are near-blank divider pages in one report; the rest include a 10-K page on which `pdfplumber` found 108 words. An empty reference page removes those words from the comparison, slightly understating that document's loss.
- **The formula's weights saw the evaluation documents.** The locked weights were fit on the same 90 documents (against an earlier version of their gold labels). The fully nested estimate (κ = 0.342) removes this bias; the locked formula's 0.378 should be confirmed on an independent corpus.
- **The human ceiling is inflated by targeted re-scoring.** Only disputed documents were re-scored, so the 0.863 agreement cannot fall and part of its rise may be regression to the mean (Section 5.1). The first-pass 0.561 is the better estimate of single-pass reliability.
- **The VLM baseline is weak.** It is a 3B model, uncalibrated, reading three pages per document. It establishes that the cheapest local VLM is not a substitute for layout features; it does not establish that VLMs in general are. A frontier VLM with the same calibration is needed for that claim.
- **Sample size.** n = 90 is modest for reporting κ to three significant figures; adding 7 hard documents during development flipped the sign of two robustness comparisons (Section 6.6). Larger-n replication is needed, and some conclusions may move with it.
- **An annotator was excluded after the fact, not adjudicated.** We exclude A3 on the basis of low agreement with both other annotators, a decision made after seeing the numbers. Understanding *why* A3 diverged would require a reconciliation session we have not yet run.
- **7 residual unresolved disagreements, and 7 restored via original scores rather than re-scored.** Even after the two-stage reconciliation in Section 5.1, 7 documents still show a disagreement between A1 and A2 after a second independent look, averaged and rounded rather than adjudicated. A further 7 documents could not be re-scored at all (the source files were no longer locatable) and are included using their original, pre-reconciliation scores — a defensible choice to avoid silently discarding data, but one that means those 7 gold labels reflect only a single round of independent scoring rather than two.
- **A small, pre-existing filename-matching gap.** 3 of the 93 consensus-labeled documents could not be automatically joined to their computed structural features due to a mismatch between the human-scoring spreadsheet's filename records and the documents as processed by the automated pipeline — an artifact of how the corpus's tracking sheet was maintained, not of the formula or the rubric. Two similar mismatches, affecting documents central to the Section 5.1 reconciliation, were caught and corrected during this evaluation; the remaining 3 were not chased down further, and are excluded from the evaluation set rather than silently included with best-guess matching.
- **No factor-decomposition validation for XGBoost or the VLM.** The RQ4 comparison (Section 6.5) evaluates all three methods on the same overall κ/ρ metrics, but only MSRI offers the factor decomposition (Section 7.2) a router would actually use operationally. A fair three-way comparison of *decomposed* recommendations, not just overall agreement, is left to future work.
- **Corpus composition is a design choice, not a random sample.** We deliberately included document families likely to span the full complexity range (financial filings, scanned forms) rather than sampling uniformly from any single realistic deployment distribution; generalization to a different document population is untested, which is also why Section 7.3 recommends per-deployment calibration rather than fixed thresholds.
- **The rubric mixes kind and degree.** Tier 4 is defined by a missing text layer (a scan), while tiers 1–3 and 5 are defined by layout density. Weighted κ treats the scale as ordinal, which assumes a simple scanned letter is "between" a dense table report and a schematic. This is a design choice worth revisiting.
- **Which visual signal matters is unresolved.** The locked weights favor raster-image density, but refit weights favor tables, and raster-image count is the weakest single feature. Whether vector-graphic signals (Section 6.6) capture what annotators respond to remains open.

---

## 9. Future Work

Ordered by what we judge to be their importance to the paper's open questions:

1. **A cheap predictor of extraction difficulty, as distinct from layout complexity.** RQ5 suggests signals computed from the cheap extraction itself, such as the share of implausibly long tokens, dictionary-word rate, or agreement between two cheap extractors, which cost no more than MSRI. These should be tested against the RQ5 loss measures, and against structure loss and downstream question-answering accuracy, which RQ5 did not measure.
2. **A frontier VLM baseline with the same calibration**, run to completion, to test whether the RQ4 gap is about VLMs or about a small one.
3. **An independent test corpus** to confirm the locked weights without the bias described in Section 5.2, and to give enough documents to separate the composite formula from box count with a paired test.
4. **Validate the lines-per-page enrichment under nested cross-validation.** The +0.035 κ lead in Section 6.6 was measured with the added term on top of a fixed formula, not refit inside each fold.
5. **Clean up the gold label**: adjudicate the 7 residual disagreements, re-score the 7 documents that kept their first-pass scores, and re-score a sample of first-pass agreements to measure how much targeted re-scoring inflated agreement.
6. **Paper 2 — routing evaluation.** Combine an input-side signal (this paper's structural-complexity score together with an extraction-difficulty signal from item 1) with a signal for the requested output task, and evaluate whether routing document-processing requests on that pair beats a fixed-model baseline on cost and quality — the original motivating question from Section 1.1.

---

## 10. Conclusion

We defined structural complexity as a layout property distinct from subject-matter difficulty or length, built a five-tier rubric that two annotators applied with moderate first-pass agreement (κ = 0.561, rising to 0.863 after blind re-scoring of disputed documents), and used the resulting 90-document gold set to compare cheap and expensive ways of predicting complexity. Layout features from a PDF's text layer recover about two-thirds of single-pass human agreement (MSRI κ = 0.378; 0.342 fully nested), and the cheap predictors are statistically tied with one another: a closed-form formula, a raw box count, and a supervised XGBoost model. A small zero-shot VLM is near chance (κ = 0.057), about 280× slower on a long document, and missed a tier-5 annual report even after reading all 139 pages. A pre-registered test of the assumption behind the routing motivation came out negative: neither MSRI nor the human tiers predict how much text `pdfplumber` loses against a Docling reference (MSRI ρ = −0.22), because the largest losses come from a word-spacing failure unrelated to layout and the most structurally complex documents have clean text layers. Perceived structural complexity is cheap to predict, but it is not extraction difficulty. A router needs the second, and finding a cheap signal for it is the next question.

---

## Reproducibility Statement

**Corpus.** 110 documents across six families (arXiv preprints, medical/clinical articles, product briefs, SEC 10-K filings, legal/municipal documents, scanned images; no scanned-image document is in the 90-document evaluation set), individually sourced from public filings, preprint servers, and vendor collateral.

**Human annotations.** Three independent annotators scored the corpus 1–5 against the published rubric. A1 and A2's 46 initial disagreements underwent a second, independent (blind to prior scores) re-scoring pass; 39 returned a determinate re-score (32 converged, 7 remained disagreements) and 7 were unrecoverable (source file unlocatable) and are retained using their original scores. A3 is excluded from gold as an inter-rater outlier.

**Formula implementation.** `pdfplumber`-based feature extraction; locked default parameters $t_{\max}=800$, $v_{\max}=5$, $b_{\max}=3$, $w_t=0.20$, $w_v=0.51$, $w_b=0.30$, $\lambda=1.5$; scanned-document override threshold 0.5 page fraction, override value 6.5.

**Gold label and weight recovery.** Consensus gold = mean(A1, A2); weight recovery via least-squares regression on reconstructed per-factor components. Calibration is leave-one-out cross-validated on the n = 90 evaluation set; the locked weights were fit on the same documents (Section 5.2), and a fully nested estimate refitting the weights in each fold is reported alongside.

**Alternative baselines.** XGBoost (100 estimators, max depth 3, learning rate 0.05) trained via LOO on 8 raw structural features, explicitly excluding MSRI's own output. Qwen2.5-VL 3B via local Ollama deployment, temperature 0, zero-shot, 3 pages sampled evenly per document, evaluated with no calibration; the full-page case study scores all 139 pages of one document with the same model and prompt.

**Extraction-loss experiment (RQ5).** Analysis plan, metrics and acceptance rule pre-registered in `extraction_loss/analysis_config.json`, first committed at `5209485` in the private development repository on 5 December 2026. The released repository was created later with fresh history, so it contains the byte-identical file, with its SHA-256 hash listed in the README, rather than that commit. The analysis script refuses to run if the file differs from its first committed version. Cheap extractor: `pdfplumber` 0.11.10, `extract_text()` with defaults. Reference: Docling 2.156.0 (docling-core 2.109.0), `do_ocr=True` (RapidOCR 3.10.0), `do_table_structure=True`, TableFormer accurate mode, `document_timeout=1800` s (configured, not enforced; Section 8.2). Word 4-grams; table rows with at least 2 non-empty cells; 2,000-replicate percentile bootstrap, seed 20261205. Reference spot-check: 30 pages (2 from each of 3 documents per gold tier, partly-scanned documents forced in, at least 3 table-heavy documents), seed 20261205. Results, per-document losses and code are in `extraction_loss/`.

**Confidence intervals.** 2,000-replicate percentile bootstrap (seed 20260816), resampling documents with replacement and re-running the full LOO quantile-calibration pipeline on each resample.

All numbers in this paper regenerate deterministically from the same corpus and annotations, except the $b_{\max}=8$ comparison in Section 6.6, whose evaluation step was run interactively and is not yet a persisted script.

---

## References

Auer, C., Lysak, M., Nassar, A., et al. (2024). Docling technical report. *arXiv preprint arXiv:2408.09869*.

Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL technical report. *arXiv preprint arXiv:2502.13923*.

Blecher, L., Cucurull, G., Scialom, T., & Stojnic, R. (2023). Nougat: Neural optical understanding for academic documents. *arXiv preprint arXiv:2308.13418*.

Chen, L., Zaharia, M., & Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. *arXiv preprint arXiv:2305.05176*.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*, 785–794.

Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.

Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220.

Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26.

Flesch, R. (1948). A new readability yardstick. *Journal of Applied Psychology*, 32(3), 221–233.

Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159–174.

Li, M., Xu, Y., Cui, L., Huang, S., Wei, F., Li, Z., & Zhou, M. (2020). DocBank: A benchmark dataset for document layout analysis. In *Proceedings of the 28th International Conference on Computational Linguistics (COLING)*.

Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2024). RouteLLM: Learning to route LLMs with preference data. *arXiv preprint arXiv:2406.18665*.

Pfitzmann, B., Auer, C., Dolfi, M., Nassar, A. S., & Staar, P. (2022). DocLayNet: A large human-annotated dataset for document-layout analysis. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)*.

Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology*, 15(1), 72–101.

Wang, B., Xu, C., Zhao, X., et al. (2024). MinerU: An open-source solution for precise document content extraction. *arXiv preprint arXiv:2409.18839*.

Xu, Y., Li, M., Cui, L., Huang, S., Wei, F., & Zhou, M. (2020). LayoutLM: Pre-training of text and layout for document image understanding. In *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD)*.

Zhong, X., Tang, J., & Jimeno Yepes, A. (2019). PubLayNet: Largest dataset ever for document layout analysis. In *2019 International Conference on Document Analysis and Recognition (ICDAR)*.
