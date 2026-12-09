---
title: "Structural Complexity Is Not Extraction Difficulty: A Pre-Registered Negative Result for Cost-Aware Document Routing"
author: "Riddhiman Sherlekar"
---

# Structural Complexity Is Not Extraction Difficulty: A Pre-Registered Negative Result for Cost-Aware Document Routing

**Riddhiman Sherlekar**
Independent Research

---

## Abstract

Pipelines that send PDFs to language models can control inference cost by routing: plain text extraction and a small model for easy documents, OCR, vision models or larger models for hard ones. A natural routing signal is how structurally complex a document looks. We test whether that signal predicts what a router needs to know, which is whether cheap text extraction will fail. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and score 90 PDFs from five document families (weighted Cohen's κ = 0.56 on a first independent pass, 0.86 after blind re-scoring of disagreements). Cheap layout features recover part of this judgment: MSRI (Multimodal Structural Richness Index), a closed-form score computed with `pdfplumber`, reaches leave-one-out κ = 0.38, tied with a raw layout-box count (0.37) and an XGBoost model (0.33), while a 3B zero-shot vision-language model scores 0.06 and runs about 280 times slower. In a pre-registered experiment we then measure how much text `pdfplumber` loses against a validated Docling reference. Neither MSRI nor the human tiers predict that loss. MSRI's Spearman correlation with 4-gram sequence loss is −0.22 (95% CI −0.43 to −0.003; the upper bound reaches zero after a disclosed correction for reference markup), and the human tiers give −0.06. SEC 10-K filings, rated among the most complex, lose 2.5% to 7.4% of their word sequence; arXiv papers lose a median of 51%, mostly because on 32 of 47 the extractor drops the spaces between words. Perceived layout complexity and extraction difficulty are different properties, and a cost-aware router needs a direct signal for the second.

---

## 1. Introduction

A system that answers questions about uploaded PDFs, or summarizes them, pays for each document twice: once to turn the file into text and once for model inference on that text. Routing can lower both costs. Documents whose text layer extracts cleanly can go to plain text extraction and a smaller model; documents that need OCR, a vision-language model (VLM) or a larger model can be sent there. The routing decision has to be made before inference, from a signal that costs little compared with the inference it is meant to save.

This project started from the intuition that the signal could be how structurally complex the document looks: how much of its content sits in tables, figures, columns and scanned images instead of running text. A memo in plain prose looks easy, and a 10-K filing with a hundred pages of financial tables looks hard. If that intuition holds, a cheap complexity score computed from the PDF would tell a router where cheap extraction will fail.

We built that score and tested the intuition. Section 3 defines structural complexity with a rubric, collects human labels for 90 documents, and benchmarks cheap and expensive predictors of the human label. Section 4 reports a pre-registered experiment that asks the question a router depends on: do documents rated as more complex lose more text when a cheap extractor reads them? On this corpus they do not: the documents rated most complex extracted well, and the worst losses came from a word-spacing failure that occurred at every complexity level.

The contributions are:

1. A five-tier structural-complexity rubric and a 90-document gold set, with first-pass and post-re-scoring agreement both reported.
2. A comparison of cheap predictors of perceived complexity (a closed-form formula, single layout counts, a supervised model) with a zero-shot VLM, under one leave-one-out protocol, including measured compute cost.
3. A pre-registered negative result: perceived structural complexity, whether rated by humans or predicted from layout features, does not predict how much text a cheap extractor loses on this corpus.
4. An analysis of what this implies for cost-aware routing, including where the extraction decision belongs relative to the choice of model.

## 2. Related Work

LLM routing systems choose a model per request. RouteLLM [Ong et al., 2024] learns from preference data to send each query to a strong or a weak model, and FrugalGPT [Chen et al., 2023] escalates through a cascade of models of increasing cost. Both work from the query and model outputs. Neither looks at the document that accompanies a request, which is the input this paper studies.

PDF conversion systems such as Docling [Auer et al., 2024], MinerU [Wang et al., 2024] and Nougat [Blecher et al., 2023] decide internally whether to trust a text layer, run OCR, or apply a layout or vision model. We use Docling as the reference converter in Section 4. Layout-analysis datasets and models, including PubLayNet [Zhong et al., 2019], DocBank [Li et al., 2020], DocLayNet [Pfitzmann et al., 2022] and LayoutLM [Xu et al., 2020], detect and label page regions. Our complexity score uses the same primitives (text blocks, tables, images) but reduces them to one number validated against human ratings. Readability formulas such as Flesch Reading Ease [Flesch, 1948] are the closest analogue in form: a closed-form score from surface features, though they measure the difficulty of reading text, not its layout.

## 3. Measuring Perceived Structural Complexity

### 3.1 Rubric and gold labels

We define structural complexity as a property of layout: how much of a document's meaning lives outside its running text, in tables, figures, multi-column arrangements or scanned images. It is independent of subject difficulty and of length. A long novel in plain prose is tier 1. The rubric (Appendix A) has five tiers, from flat single-column text (1) to spatial or schematic content such as blueprints and nested multi-axis tables (5), with a decision tree and a five-document calibration exercise.

The corpus has 110 documents from six families: arXiv preprints, medical articles, product briefs, SEC 10-K filings and annual reports, legal and municipal documents, and scanned images. Three annotators scored the corpus independently. Annotators A1 and A2 agreed moderately (weighted Cohen's κ [Cohen, 1960; Cohen, 1968] = 0.561); A3 agreed poorly with both (κ = 0.128 and 0.273) and was excluded, a decision made after seeing these numbers. A1 and A2 then re-scored the 46 documents they disagreed on, each blind to both earlier scores. On the 90 documents that form the evaluation set, agreement after re-scoring is κ = 0.863 (95% CI [0.78, 0.93]). Because only disputed documents were re-scored, this second figure can only rise and overstates single-pass reliability; we treat 0.561 as the reliability of one independent pass. The gold label is the rounded mean of A1 and A2. Appendix C gives the full annotation record, and Table 3 (Section 6) lists every exclusion and data issue in one place.

**What the human label measures.** The annotation guide puts this definition into practice through extraction. It asks annotators to rate "how difficult it would be for an automated system to extract and interpret" a document's content, and each tier definition includes a prediction about extraction; tier 1, for example, reads "A basic text extractor would capture the full content perfectly" (Appendix A quotes all five). Annotators judged this from the page alone, spending 60 to 90 seconds looking at each document's structure without reading it, and the rubric's criteria are visual: columns, tables, figures, scanned pages and whether text can be selected. The gold label is therefore a visual judgment of expected extraction difficulty, which we call perceived structural complexity. The separation between layout and extraction that this paper reports comes from measurement, not from the instructions: the extraction-loss experiment compares the annotators' expectations, and features that predict them, with the extraction loss we measured. A rubric worded in purely visual terms might yield different labels; we did not test one.

**Documents without a text layer.** Tier 4 covers scans, image files and PDFs whose text cannot be selected. For these documents the cheap path has no text to read, so they form a separate routing regime: a check for an extractable text layer can identify them before any complexity judgment is needed. MSRI's scanned-page flag (Appendix B) is one such check, though it has not been tested against human labels. The evaluation set contains no document from the scanned-image family and none whose pages are mostly scanned, so the results in this paper concern PDFs with a usable text layer.

### 3.2 The MSRI score

MSRI, the Multimodal Structural Richness Index, is a closed-form score computed from `pdfplumber` output. For each page it counts words, raster images and tables, converts them into three bounded densities, and takes a weighted sum (text 0.20, visual 0.51, tables 0.30). It scales that sum by a multiplier that grows with the number of layout boxes (paragraphs, tables and images) on the page. The document score averages the page scores and applies a logarithmic length multiplier. Documents whose pages are mostly scanned receive a fixed override score. Appendix B gives the equations. The weights were recovered by regressing the gold labels on the three factor components, so they were fit on the evaluation documents; Section 3.4 reports a fully nested estimate that removes this bias.

### 3.3 Evaluation protocol

All predictors are scored against the gold label with weighted κ and with Spearman's ρ [Spearman, 1904], using leave-one-out cross-validation. A continuous score is mapped to tiers by quantile calibration: each held-out document is placed at its percentile rank among the training documents and assigned the tier that reproduces the training label frequencies. Every predictor except the VLM, which outputs tiers directly, receives the same calibration. Confidence intervals come from a 2,000-replicate percentile bootstrap (Efron, 1979) that resamples documents and reruns the whole procedure.

### 3.4 Results

**Table 1. Agreement with the human gold label (n = 90, leave-one-out).**

| Predictor | Weighted κ | Spearman ρ |
|---|---|---|
| Human, first independent pass (A1 vs. A2) | 0.561 | |
| MSRI, locked weights | 0.378 [0.24, 0.51] | 0.549 |
| MSRI, weights refit inside each fold (fully nested) | 0.342 | 0.546 |
| Layout-box count | 0.369 | 0.557 |
| Table count | 0.363 | 0.572 |
| XGBoost on 8 layout features | 0.332 | 0.530 |
| Qwen2.5-VL 3B, zero-shot, 3 pages per document (n = 87) | 0.057 | 0.224 |

MSRI reaches about two-thirds of the first-pass human agreement (0.378 against 0.561). It is statistically tied with a plain count of layout boxes and with an XGBoost regressor (Chen & Guestrin, 2016) trained on eight raw layout features that exclude MSRI's own output. Its advantage over the box count is that it splits the score into text, visual and table shares; it is not more accurate.

The VLM baseline is Qwen2.5-VL 3B (Bai et al., 2025), run locally through Ollama at temperature 0, shown the rubric and three pages per document, with no calibration. It scored near chance and rated most documents tier 1. This is a weak baseline: the model is small and uncalibrated, and its Spearman ρ, which calibration would not change, is 0.224. Reading more pages did not help on the one document we tried. On all 139 pages of a 10-K filing that both annotators rated tier 5, the model's highest per-page rating was tier 3.

On that 139-page filing, MSRI's feature extraction and scoring took 11.76 seconds; the local VLM took 55.4 minutes, about 24 seconds per page, roughly 280 times longer. Across the 110-document corpus (median 10 pages), MSRI took a median of 0.8 seconds per document on a CPU, with no model call. Box count and XGBoost use the same extraction and cost about the same.

At this point the cheap layout predictors are an adequate, inexpensive measure of how complex a document looks to an annotator. Section 4 tests whether that is what a router needs.

## 4. A Pre-Registered Test: Does Perceived Complexity Predict Extraction Loss?

### 4.1 Design

The routing intuition assumes that a document rated more complex is one a cheap extractor will handle worse. Before computing any loss value we committed the loss metrics, predictors, primary test, sensitivity set and the acceptance rule for the reference to a private development repository (see Reproducibility). The analysis script checks a hash of that configuration and refuses to run if it has changed.

For each of the 90 documents we compare the text returned by `pdfplumber` 0.11.10 (`extract_text()` with default settings; MSRI reads its features from the same library) against a reference conversion by Docling 2.156.0 with OCR enabled and TableFormer in accurate mode. Docling converted all 90 documents (2,738 pages) without error. Both texts are Unicode-normalized, lowercased and stripped of markdown syntax and punctuation. The metrics are:

- **Sequence loss:** 1 minus the multiset recall of the reference's word 4-grams in the cheap output. It rises when words are missing, wrong or out of order.
- **Text loss** (1 minus unigram recall) and **order loss** (sequence loss minus text loss), which separate missing words from scrambled ones.
- **Table-row loss:** the share of reference table rows with at least two non-empty cells whose tokens do not appear in order on one line of the cheap output (56 documents have such rows).

The primary test is Spearman's ρ between MSRI and sequence loss on all 90 documents, with a bootstrap confidence interval, plus a paired bootstrap of the difference between MSRI's ρ and the box count's ρ. A sensitivity set drops the two documents with at least 10% scanned pages.

### 4.2 Validating the reference

Docling is itself a model, so its output was checked before use. The pre-registered rule required at least 24 of 30 sampled pages (two pages from each of three documents per gold tier) to be rated usable or minor by a human checker comparing the conversion with the rendered page; the checker saw no scores or tiers. The result was 21 usable, 6 minor and 3 unusable (27 of 30), with at least 5 of 6 acceptable pages in every tier, so the reference was accepted. The three unusable pages are dominated by images, which Docling replaces with a placeholder. Two pages appeared to be missing their first paragraph; in both, the paragraph had started on the previous page, and Docling assigns it to that page, where we confirmed it is present. Loss is computed per document, so this has no effect on the results.

### 4.3 Results

**Table 2. Spearman ρ between each predictor and extraction loss (n = 90; 56 for table-row loss; 87 for the VLM). Only the MSRI and sequence-loss cell is the pre-registered test; the others are exploratory.**

| Predictor | Sequence loss | Text loss | Order loss | Table-row loss |
|---|---|---|---|---|
| MSRI | **−0.22** [−0.43, −0.003] | 0.01 | −0.27 | −0.24 |
| Layout-box count | −0.28 | −0.04 | −0.40 | −0.32 |
| Page count | −0.31 | −0.07 | −0.48 | −0.34 |
| Word count | −0.31 | −0.10 | −0.33 | −0.30 |
| Human gold tier (mean) | −0.06 | 0.00 | −0.08 | −0.22 |
| VLM tier | −0.11 | −0.01 | −0.09 | 0.04 |

MSRI correlates negatively with sequence loss (ρ = −0.22, 95% CI [−0.43, −0.003]): documents it rates more complex lost, if anything, slightly less text. The box count does no better (difference in ρ, MSRI minus box count: +0.06, CI [−0.05, 0.17]), and the sensitivity set agrees (ρ = −0.24, CI [−0.44, −0.02], n = 88). Used to flag the half of the corpus with above-median loss, MSRI has a ROC AUC of 0.38. The human tiers are not predictive either (ρ = −0.06, CI [−0.29, 0.16]), so the failure is not a matter of MSRI approximating human judgment poorly. Because the guide asked annotators to anticipate extraction difficulty (Section 3.1), this is also a test of visual judgments of extraction difficulty, and those judgments did not predict measured loss. No measure of perceived complexity predicts text loss (all |ρ| ≤ 0.12 across the predictors we tested), and every size-related measure correlates negatively with order loss: longer documents lost a smaller share of their word sequence.

MSRI's table share might be expected to predict table-row loss. It does not, once overall MSRI is controlled for (partial ρ = 0.06).

### 4.4 Where the loss occurs

Median sequence loss is 0.05 for the ten 10-K filings, 0.09 for the four legal documents and 0.51 for the 47 arXiv papers. Each 10-K filing lost between 2.5% and 7.4% of its word 4-grams. These long, table-dense documents are among those humans and MSRI rate as most complex, and their text layers extract cleanly.

The arXiv losses have a specific cause. On 32 of the 47 papers, `pdfplumber`'s default extraction drops the spaces between words, so a sentence comes out as one long token ("whilegenerativeartificialintelligence"). We count a paper as affected when more than 2% of its normalized tokens are 20 or more characters long; the count depends on this rule. This is real loss for any retrieval or summarization step that receives the text. It follows from how the PDF encodes glyph spacing, not from layout: the affected papers span every human tier from 1 to 5 (median 4), and MSRI's correlation with the share of run-together tokens is 0.08. In an exploratory analysis that was not pre-registered, removing the 32 affected papers makes the MSRI correlation more negative (ρ = −0.45, CI [−0.69, −0.17], n = 58), so the spacing failure does not by itself explain the result.

### 4.5 Disclosed correction for reference markup

A code review after the pre-registered analysis found text in Docling's markdown that the cheap extractor can never produce. HTML escapes turn into tokens (`&amp;` becomes "amp"; 1,038 occurrences in 54 documents), placeholders such as `<!-- image -->` (831 in 79 documents) and `<!-- formula-not-decoded -->` (510 in 23) are present, and link URLs are kept. The pre-registered metric counts all of these as lost text. In table-row loss, a merged cell that Docling repeats across columns (17% of qualifying rows) makes a fully recovered row count as lost. Removing these artifacts and rerunning the same tests, an analysis that was not pre-registered, gives ρ = −0.21 (CI [−0.41, +0.01]) for MSRI against sequence loss, a box-count difference of +0.05 (CI [−0.06, +0.15]), ρ = −0.22 (CI [−0.42, −0.004]) on the sensitivity set, and ρ = −0.29 against table-row loss. The conclusion that perceived complexity does not predict loss is unchanged. Whether the correlation is reliably negative depends on this artifact handling, so we describe the result as non-positive, not as reversed.

## 5. Implications for Cost-Aware Routing

The results separate two properties that the routing intuition treated as one. Perceived structural complexity describes the page as a reader sees it, and annotators can rate it with moderate reliability and cheap features can predict it. Extraction difficulty depends on how faithfully the PDF's text layer encodes that page, including properties such as glyph spacing that are invisible on the rendered page. On this corpus the two are unrelated.

This has a consequence for the order of routing decisions. In a text-only pipeline, words that the extractor drops are absent from the model's input, and choosing a larger model at inference time cannot restore them. Sending a document to a bigger model because it looks complex would spend more on documents like the 10-K filings, which extracted well, and would not help documents like the affected arXiv papers, whose losses happen before inference. A router should first decide how to extract a document (trust the text layer, change extractor, or use OCR or a VLM) and then choose the model for the task. This ordering is an argument from the results above; we did not measure inference cost or answer quality.

The extraction decision needs its own signal. The run-together tokens that marked the arXiv failure can be counted in the cheap output, at no more cost than MSRI, since both start from the same `pdfplumber` pass. Other candidates that use only the cheap output are the share of tokens found in a dictionary and the agreement between two cheap extractors. We have not tested any of these as predictors; Section 7 describes how we plan to.

The complexity score still has uses. It describes a corpus, and its factor shares are a reasonable starting point for choosing handling, such as table-aware extraction for table-dominated documents. That mapping is a proposal; the one direct test we ran, table share against table-row loss, was negative.

## 6. Limitations

Table 3 collects every exclusion, correction and data issue in the study, with its size and its effect on the results. The broader limits of scope follow the table.

**Table 3. Exclusions, corrections and data issues. "Where" gives the section or appendix that reports each one.**

| Issue | Size | Handling and effect on results | Where |
|------------------------------|--------------------|----------------------------------------------|---------|
| Annotator A3 excluded after agreement was computed | 1 of 3 annotators (κ 0.128 and 0.273 with the others) | Gold label uses A1 and A2 only | 3.1, C |
| Re-scoring limited to disputed documents | 46 of 93 documents | Agreement rises from 0.561 to 0.863, which overstates reliability; 0.561 is reported as single-pass reliability | 3.1, C |
| Source file lost before re-scoring | 7 documents | Original scores kept | C |
| Disagreement after re-scoring | 7 documents | The two scores are averaged | C |
| Consensus label with no feature record | 3 of 93 documents | Excluded, leaving n = 90 | C |
| Rubric wording refers to extraction | All five tiers | Label read as a visual judgment of expected extraction difficulty | 3.1, A |
| No mostly scanned documents | 0 in the evaluation set | Results cover PDFs with a usable text layer only; the scanned override is untested | 3.1, B |
| Partly scanned documents | 2 with at least 10% scanned pages | Excluded in the sensitivity set; ρ = −0.24 without them | 4.1, 4.3 |
| Formula weights fit on the evaluation documents | 3 weights | Fully nested κ = 0.342 reported alongside 0.378 | 3.4, D |
| VLM did not score every document | 3 of 90 documents | VLM results use n = 87 | 3.4 |
| Reference checked by one checker | 30 pages | 27 of 30 acceptable; agreement on the check cannot be reported | 4.2 |
| Docling timeout not enforced | 1 document (197 pages, 59 minutes) | Output complete and used | 6 |
| Empty reference pages | 24 pages in 6 documents | Slightly understates those documents' loss | 6 |
| Reference markup counted as loss | Escapes in 54 documents, placeholders in 79 | Post hoc correction gives ρ = −0.21 [−0.41, +0.01]; result described as non-positive | 4.5 |
| Word-spacing count depends on a threshold | 32 of 47 arXiv papers | Rule: more than 2% of tokens 20 or more characters long | 4.4 |

- **Scope of the negative result.** It covers one cheap extractor (`pdfplumber` with default settings), one reference (Docling) and loss of words. It does not measure loss of table structure, text inside images (absent from both outputs), or downstream answer quality. Another extractor could produce a different loss profile, although the negative correlation remains after the spacing-affected papers are removed.
- **No inference measurements.** We measured the cost of computing the routing signal and of one VLM baseline. We did not measure LLM inference cost, token counts or answer quality under any routing policy.
- **VLM baseline.** A 3B model, uncalibrated, reading three pages. It does not represent larger VLMs.
- **Sample.** Ninety documents chosen to span the complexity range, not a random sample of any deployment. No mainly scanned document is in the evaluation set, so the result says nothing about documents without a usable text layer.

## 7. Conclusion and Next Steps

Annotators can rate how structurally complex a PDF looks with moderate reliability, and cheap layout features predict that rating about as well as a supervised model and far better than a small VLM, at a small fraction of the VLM's cost. In a pre-registered test, neither the predicted nor the human rating predicted how much text a cheap extractor loses. The documents rated most complex extracted well, and the largest losses came from a spacing failure that occurred at every tier. A cost-aware router therefore needs a direct, cheap estimate of extraction quality before it chooses a model.

Our next study will test such estimates, computed from the cheap extraction itself, against extraction loss on a new held-out corpus, since the run-together-token signal was found on this one. It will also measure what this paper did not: inference cost, latency and answer quality for each route and model size.

## Reproducibility

Code, configuration, per-document losses and the full technical report are in the project repository. The pre-registered configuration (`extraction_loss/analysis_config.json`) was committed on 5 December 2026 in a private development repository (commit `5209485`), before any loss value was computed. The released repository was created later with fresh history and does not contain that commit; it includes the configuration file, byte-identical to the pre-registered version, and its README lists the file's SHA-256 hash. Versions: `pdfplumber` 0.11.10; Docling 2.156.0 (docling-core 2.109.0, RapidOCR 3.10.0). Bootstrap seeds: 20261205 for Section 4, 20260816 for Section 3. XGBoost: 100 estimators, maximum depth 3, learning rate 0.05.

---

## Appendix A. The Five-Tier Rubric

| Tier | Name | Definition given to annotators |
|----|--------------|------------------------------------------------|
| 1 | Flat / Linear | Clean, continuous text with no meaningful layout breaks. Reads like a typed letter or plain essay. A basic text extractor would capture the full content perfectly. |
| 2 | Lightly Segmented | Mostly text-based but with noticeable structural elements — multi-column layouts, a few small graphics, reference sections, or simple data tables. A text extractor would capture most content but might struggle with column order or skip a figure caption. |
| 3 | Moderate Layouts | Structure actively competes with text for space. Multiple graphic elements, dense data tables, or a complex page hierarchy where text, images, and tables are mixed throughout. A text extractor would produce garbled or incomplete output. |
| 4 | High Structural Deficit | The document cannot be read as text at all, or contains large portions that are image-only. Automated extraction would either fail completely or produce near-useless output without OCR or a vision model. |
| 5 | Extreme / Chaotic | The document's primary content is spatial, schematic, or multi-dimensional in a way that cannot be conveyed by text extraction alone. Structure is deeply nested or visually encoded. Even a vision model would need significant effort to parse it correctly. |

Tier definitions are quoted from the annotation guide.

The guide introduces the task as rating "how difficult it would be for an automated system to extract and interpret its content", adding that "this is about layout and structure, not about how intellectually difficult the topic is". Each tier also lists visual indicators (for tier 2, a two-column layout, one to three figures, one or two basic tables) and an "ask yourself" question. Annotators spent 60 to 90 seconds looking at each document without reading it. The guide includes a seven-step decision tree (for example, "can you select and copy text from this file? If no, score 4 and stop"). The calibration answer key was revised after annotation: annotators, including one who scored twice months apart, rated a 128-page annual report with 132 tables as tier 5, not the tier 3 we had intended.

## Appendix B. The MSRI Formula

For each page, `pdfplumber` gives word count $w$, visual count $v$ (raster images covering at least 1% of the page), table count $b$, and paragraph count $p$, with $\mathrm{boxes} = p + b + v$. The densities are

$$
\varphi_t = \min\!\left(1, \frac{\log(w+1)}{\log(t_{\max}+1)}\right), \qquad
\psi_v = \min\!\left(1, \frac{v}{v_{\max}}\right), \qquad
\tau_b = \min\!\left(1, \frac{b}{b_{\max}}\right),
$$

the fragmentation multiplier is $L = 1 + \log(1 + \mathrm{boxes})$, and the page score is

$$
s_{\text{page}} = \left(w_t \varphi_t + w_v \psi_v + w_b \tau_b\right) L .
$$

The document score over $N$ pages is

$$
\text{MSRI} = \left(\frac{1}{N}\sum_{p=1}^{N} s_{\text{page}}\right)\left(1 + \lambda \log N\right).
$$

Parameters: $t_{\max}=800$, $v_{\max}=5$, $b_{\max}=3$, $w_t=0.20$, $w_v=0.51$, $w_b=0.30$, $\lambda=1.5$. A page is flagged as scanned if it has fewer than 5 extractable words and at least one visual element, rectangle or vector drawing. If more than half of a document's pages are flagged, its score is set to a fixed 6.5. The rubric puts such documents in tier 4, but 6.5 is above 97% of evaluation-set scores, so quantile calibration on this corpus would place it in tier 5; a router should act on the scanned flag itself. The override has not been checked against human labels because no such document is in the evaluation set. MSRI ranges from about 0.6 to 8.7 on the corpus before the override.

## Appendix C. Annotation Record

| Comparison | n | Weighted κ |
|---|---|---|
| A1 vs. A2, first independent pass | 93 | 0.561 |
| A1 vs. A2, after blind re-scoring of the 46 disagreements | 90 | 0.863 (Spearman ρ 0.916) |
| A1 vs. A3, first pass (A3 excluded) | 93 | 0.273 |
| A3 vs. A2, first pass (A3 excluded) | 94 | 0.128 |

Of the 46 re-scored documents, 39 received a new score from both annotators (32 now agree, 7 still disagree and are averaged), and 7 could not be re-scored because the source file could no longer be located; those keep their original scores. Of 93 documents with a consensus label, 3 could not be matched to their feature records and are excluded, leaving 90. Gold tiers in the evaluation set: tier 1, 5 documents; tier 2, 15; tier 3, 21; tier 4, 23; tier 5, 26.

## Appendix D. Robustness of the Complexity Score

None of these checks moved κ outside the bootstrap noise band. Refitting the weights inside each fold gives 0.27, 0.34 and 0.39 for text, visual and table (stable within 0.02 across folds) and κ = 0.342. Raising the table cap $b_{\max}$ from 3 to 8 gives κ = 0.389. Adding a lines-per-page term for vector graphics gives κ = 0.413, but the term was not refit under nested cross-validation, so we do not adopt it. Adding 7 hard documents during development reversed the sign of two of these three differences, so differences of a few hundredths of κ at n = 90 should not be read as directional.
