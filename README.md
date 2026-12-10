# Layout Complexity Does Not Predict Extraction Loss

Code, data and paper sources for *Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models* (Riddhiman Sherlekar).

Paper: [arXiv:2612.14284](https://arxiv.org/abs/2612.14284)

The paper tests whether how structurally complex a PDF looks predicts how much text a cheap extractor (`pdfplumber`) loses against a reference conversion (Docling). It introduces MSRI (Multimodal Structural Richness Index), a closed-form layout score, and compares it with human ratings, single layout counts, XGBoost and a small vision-language model.

## Contents

| Path | What it is |
|---|---|
| `msri_preprint.md`, `arxiv_preprint/` | Preprint source and LaTeX build (`python arxiv_preprint/build_preprint.py`) |
| `msri_paper_short.md`, `arxiv_short/` | Short version |
| `msri_paper.md`, `arxiv/` | Full technical report |
| `msri-forumla.py` | The MSRI score |
| `annotation_guide.md` / `.pdf` | The rubric and instructions given to annotators |
| `annotator_scores_first_pass.xlsx` | First independent scoring pass by annotators A1, A2 and A3 |
| `annotator_rescoring.xlsx` | Blind second pass by A1 and A2 on the documents they disagreed on |
| `annotator_scores.xlsx` | Scores after re-scoring; used to build the gold label |
| `gold_labels_full.csv`, `ground_truth_consensus.json` | Gold labels (rounded mean of A1 and A2) |
| `kappa_pairwise.py`, `bootstrap_ci.py`, `baseline_comparison.py`, `xgboost_baseline.py`, `vlm_baseline.py`, `regression_weights.py`, ... | Experiments for the complexity benchmark |
| `extraction_loss/` | The pre-registered extraction-loss experiment: frozen configuration, code, tests, per-document results and the reference spot-check |
| `documents_manifest.csv` | File name, size and SHA-256 of each of the 110 corpus documents |

Annotators are identified by role only. A3 was excluded from the gold label after low agreement with both other annotators (see the paper).

## Documents are not redistributed

The 110 corpus PDFs (arXiv preprints, medical articles, product briefs, SEC 10-K filings and annual reports, legal and municipal documents, scanned images) belong to their publishers and are not included. `documents_manifest.csv` lists each file with its SHA-256 hash so a rebuilt corpus can be checked against the one used. `load_documents.py` downloads part of the corpus; its SEC EDGAR step needs a contact string in the `SEC_USER_AGENT` environment variable, as SEC requires. Place the files in `documents/` to rerun the pipeline.

## Reproducing the human-agreement numbers

```
pip install -r requirements.txt openpyxl
python kappa_pairwise.py
```

`kappa_pairwise.py` reads `annotator_scores.xlsx`. Pointed at `annotator_scores_first_pass.xlsx` instead, it gives the paper's first-pass weighted kappas: A1 vs. A2 0.561 (n = 93), A1 vs. A3 0.273 (n = 93), A3 vs. A2 0.128 (n = 94).

## Pre-registration

The extraction-loss analysis plan (`extraction_loss/analysis_config.json`, SHA-256 `9dfdae7f6f59129562d8510b380e4f6d775c7f80d0efa384a2d070c436614f8c`) was committed on 2026-12-05 in the private development repository (commit `5209485`), before any loss value was computed. This public repository was created later with fresh history, so that commit is not part of it. The file here is byte-identical to the pre-registered version, and `extraction_loss/analysis.py` refuses to run if the configuration differs from its first committed version.

## Citation

```bibtex
@misc{sherlekar2026layout,
  title         = {Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models},
  author        = {Sherlekar, Riddhiman},
  year          = {2026},
  eprint        = {2612.14284},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.14284}
}
```

## License

MIT (see `LICENSE`).
