# Document Complexity Annotation Guide
**MSRI Research — Structural Complexity Rubric**
Version 1.0

---

## Before You Begin

### What you are doing
You are rating how **structurally complex** each document is — how difficult it would be for an automated system to extract and interpret its content. This is about **layout and structure**, not about how intellectually difficult the topic is.

A PhD-level paper written in clean single-column text is **structurally simple**.
A one-page scanned handwritten form is **structurally complex**.

### What you are NOT doing
- Do not rate how difficult the subject matter is to understand
- Do not rate document length alone (a long simple document is still simple)
- Do not rate writing quality or language
- Do not rate whether you agree with the content

### What to open
Open each file directly (PDF viewer or image viewer). Spend **60–90 seconds** visually scanning it before scoring. You do not need to read it — you are looking at its structure.

---

## The Five-Point Rubric

Score each document on a scale of **1 to 5**. Only whole numbers are allowed (1, 2, 3, 4, or 5).

---

### Score 1 — Flat / Linear

**Definition:** Clean, continuous text with no meaningful layout breaks. Reads like a typed letter or plain essay. A basic text extractor would capture the full content perfectly.

**What you will see:**
- Single column of text running top to bottom
- Standard paragraph breaks, normal font sizing
- No charts, diagrams, or embedded images
- No tables, or at most one simple reference list
- Headers and footers are plain text, not graphical

**Real examples from this dataset:**
- `research-Department-of-Error_2017_lancet.pdf` — a one-paragraph journal correction. Pure flowing text, no images.
- `research-Artificial-intelligence-in-health-care--within-tou.pdf` — a short Lancet commentary. Single column, no figures.
- `reseach-WHO-leadership-is-essential-for-the-elimination-of.pdf` — a brief WHO position statement. Linear text throughout.

**Ask yourself:** If I copied and pasted this PDF into a plain text editor, would I lose any meaningful information? If **no**, it is a 1.

---

### Score 2 — Lightly Segmented

**Definition:** Mostly text-based but with noticeable structural elements — multi-column layouts, a few small graphics, reference sections, or simple data tables. A text extractor would capture most content but might struggle with column order or skip a figure caption.

**What you will see:**
- Two-column academic layout (common in journal papers)
- A small number of figures or photos (1–3 per document)
- Simple numbered/bulleted reference lists
- One or two basic tables (e.g. a comparison table with 3–4 columns)
- Clean digital forms with labeled fields

**Real examples from this dataset:**
- `research-Concerns-about-cardiotoxicity-in-the-HERA-trial_la.pdf` — a short Lancet letter. Two-column layout, minor citation list, no charts.
- `research-Are-new-technologies-translatable-to-point-of-care.pdf` — a short medical article. A couple of small figures, structured abstract.
- `pb-falcon-cloud-security-cdr-data-sheetpdf.pdf` — a product data sheet. Light two-column design, a few icon graphics, brief bullet lists.
- `pb-splunk-app-for-aws.pdf` — a solution brief. Clean layout with a small number of screenshots.

**Ask yourself:** Are the structural elements (columns, graphics) minor additions to what is fundamentally a text document? If **yes**, it is a 2.

---

### Score 3 — Moderate Layouts

**Definition:** Structure actively competes with text for space. Multiple graphic elements, dense data tables, or a complex page hierarchy where text, images, and tables are mixed throughout. A text extractor would produce garbled or incomplete output.

**What you will see:**
- Dense financial tables spanning multiple pages (balance sheets, income statements)
- Multiple charts, diagrams, or technical figures per page
- Mixed page layouts where columns, pull quotes, and images are interleaved
- Technical specs with nested bullet hierarchies and inline icons
- Academic papers with many figures, equations, and structured appendices

**Real examples from this dataset:**
- `10k-2025-cisco-full-annual-report.pdf` — a full annual report. Pages of financial tables, multi-column narrative, charts throughout.
- `10k-GOOG-10-K-2025.pdf` — dense SEC filing. Extensive tabular financial data, risk factor sections, exhibit lists.
- `pb-MSFT-Microsoft-Surface-Pro-11th-Edition-Fact-Sheet.pdf` — a product fact sheet. Mixed image-text hierarchy, spec tables, brand graphics.
- `arxiv_2407.01572.pdf` — a research paper. Multi-column, several figures and equations, structured sections.

**Ask yourself:** Would a reader need to look at the page *layout* (not just read top-to-bottom) to understand the content? If **yes**, it is at least a 3.

---

### Score 4 — High Structural Deficit

**Definition:** The document cannot be read as text at all, or contains large portions that are image-only. Automated extraction would either fail completely or produce near-useless output without OCR or a vision model.

**What you will see:**
- Scanned paper documents (pages are photos of printed text)
- Handwritten content (forms, notes, signatures)
- Low-contrast or degraded text (photocopies, faded ink)
- Image files (JPG, PNG, TIFF) that represent a document
- PDFs where text selection is impossible or selects garbled characters
- Documents heavily mixed with scanned and digital sections

**How to test:** Try selecting text in your PDF viewer. If you cannot select any text, or if selected text appears as gibberish, it is a strong indicator of score 4.

**Real examples from this dataset:**
- `scanned-2063075627.jpg` — a scanned email/letter. No text layer at all.
- `scanned-slerexe_company_scanned.pdf` — a scanned company document. Image-only pages.
- `scanned-Handwritten-Concern-Form-reporting-Domestic-Abuse-Good-Example.pdf` — a handwritten form. Partially printed, partially handwritten.
- All `scanned-*.jpg` files — image captures of physical documents.

**Ask yourself:** Would this document require a separate OCR or image-understanding step before any text processing could happen? If **yes**, it is a 4.

---

### Score 5 — Extreme / Chaotic

**Definition:** The document's primary content is spatial, schematic, or multi-dimensional in a way that cannot be conveyed by text extraction alone. Structure is deeply nested or visually encoded. Even a vision model would need significant effort to parse it correctly.

**What you will see:**
- Engineering or architectural blueprints with dimensions, callouts, and legends
- Electrical circuit schematics with embedded component tables
- Complex multi-axial financial schedules (e.g. cross-tabulated across entity, period, and currency simultaneously)
- Documents that are primarily diagrams with textual annotations rather than text with diagrams

**Note:** This tier is rare. If you are unsure between 4 and 5, default to 4. A score of 5 should feel obviously extreme.

**Ask yourself:** Would even a human analyst need to *redraw or reconstruct* the document structure to extract the information? If **yes**, it is a 5.

---

## Step-by-Step Decision Process

Work through these questions in order. Stop at the first question that gives you a definitive answer.

```
1. Is this file an image (JPG, PNG, TIFF)?
   └── YES → Score 4. Stop.

2. Open the file. Can you select and copy text from it?
   └── NO (or text appears as symbols/gibberish) → Score 4. Stop.

3. Does the document contain handwritten content covering more than
   one full page?
   └── YES → Score 4. Stop.

4. Does the document contain engineering blueprints, circuit diagrams,
   or multi-axial nested data tables as its PRIMARY content?
   └── YES → Score 5. Stop.

5. Count the approximate number of:
   (a) Distinct figures, charts, or photos
   (b) Data tables with more than 3 columns

   If (a) > 8  OR  (b) > 5  across the whole document → Score 3.
   If (a) > 20 AND (b) > 10 across the whole document → Consider Score 5.

6. Is the page layout multi-column throughout with figures regularly
   interrupting the text flow?
   └── YES, and there are several figures or tables → Score 3.
   └── YES, but figures and tables are minor → Score 2.

7. Is the document mostly continuous flowing text?
   └── YES, with no tables and at most 2 images → Score 1.
   └── YES, but with some tables, reference lists, or minor graphics → Score 2.

Still unsure? Default to the lower of your two candidate scores and
note your uncertainty in the Comments field.
```

---

## Calibration Exercise

**Complete this before annotating your assigned batch.** Score these five documents and check your answers against the key below. If you score any of them incorrectly, re-read the rubric description for that tier before continuing.

| # | File to open | Your score |
|---|---|---|
| C1 | `research-Department-of-Error_2017_lancet.pdf` | _______ |
| C2 | `research-Concerns-about-cardiotoxicity-in-the-HERA-trial_la.pdf` | _______ |
| C3 | `10k-2025-cisco-full-annual-report.pdf` | _______ |
| C4 | `scanned-2063075627.jpg` | _______ |
| C5 | `pb-splunk-app-for-aws.pdf` | _______ |

**Answer key (revised after formal annotation):** C1=2–3, C2=2–3, C3=5, C4=4, C5=3

**A note on why this key changed.** The values above are not the original design intent — they are what independent annotators actually converged on once scoring the full corpus, not just these five isolated examples. C3 (`10k-2025-cisco-full-annual-report.pdf`) was originally keyed at 3; both real annotators independently scored it 5, and a single annotator who scored it twice, months apart, gave it 5 both times. The document has 132 detected tables and 17 mixed graphics across 128 pages — don't undercount structural density in long financial/technical documents just because the subject matter feels routine. C1 and C2 are given as ranges because real annotators genuinely split between those two tiers on both — treat a 2-vs-3 call on documents like these as a legitimate borderline case, not a scoring error. If your own score lands within the listed range (or matches exactly for C3/C4/C5), you're calibrated; use the decision tree in Steps 1–7 above to reason about *why*, rather than treating this table as a strict target to hit.

---

## Common Mistakes to Avoid

**"This paper is about a hard topic, so it should be a 4."**
Topic difficulty is irrelevant. A quantum physics paper in clean single-column layout is a 1.

**"This is 300 pages long, it must be a 5."**
Length alone does not raise the score. A 300-page novel in plain text is a 1.

**"This looks professional and polished, so it is more complex."**
High production quality (nice fonts, brand colours) does not mean structural complexity. A well-designed two-column brochure is a 2.

**"I can read the scanned document easily, so it is not a 4."**
Human readability is not the test. The test is whether automated text extraction would work. Clearly photographed text that humans read easily is still a 4.

**"It has some tables, so it must be at least a 3."**
One or two simple tables do not move a document above a 2. The question is whether tables and figures *dominate* the page layout.

---

## What to Do in Edge Cases

**Partially scanned documents (some pages scanned, some digital):**
Score based on the dominant portion. If more than half the pages are scanned, score 4. If only 1–2 pages out of 20 are scanned, score 3 (note it in comments).

**Documents you cannot open:**
Mark as `FAILED — could not open` in the Comments field. Do not guess.

**Documents in a foreign language:**
Language does not affect the score. Score the structure only.

**Very short documents (1–2 pages):**
Score them on structure, not length. A one-page scanned form is a 4. A one-page plain memo is a 1.

**You genuinely cannot decide between two adjacent scores:**
Choose the lower score and write both candidates in Comments (e.g. "Borderline 2/3 — has 4 tables but very clean layout").

---

## The Annotation Form

Fill in one row per document. Use the exact filename as shown.

| Field | Instructions |
|---|---|
| **Filename** | Exact filename including extension (copy from the file list) |
| **Score** | Integer 1–5 only |
| **Primary reason** | One sentence: the main structural feature that determined your score |
| **Key signals observed** | Check all that apply: [ ] Scanned/image [ ] Handwritten [ ] Multi-column [ ] Dense tables [ ] Many figures [ ] Nested layouts [ ] Flowing text only |
| **Confidence** | High / Medium / Low |
| **Comments** | Any borderline notes, uncertainty, file issues |

**Example completed row:**

| Filename | Score | Primary reason | Key signals | Confidence | Comments |
|---|---|---|---|---|---|
| `10k-amazon.pdf` | 3 | Dense financial tables across 80+ pages with mixed narrative sections | ✓ Dense tables, ✓ Multi-column | High | Classic 10-K structure |
| `scanned-13091906.jpg` | 4 | Image file — no text layer, fully scanned | ✓ Scanned/image | High | — |
| `research-Dangerous-words_lancet.pdf` | 2 | Two-column journal layout with one small figure | ✓ Multi-column | High | Borderline 1/2 — very short |

---

## Time Expectation

- **Per document:** 60–90 seconds for clear cases, up to 3 minutes for borderline ones
- **Full batch of 110 documents:** approximately 2.5–3 hours
- Take a 10-minute break halfway through — fatigue causes score drift

---

## Questions

If you are unsure about a specific document, mark your confidence as **Low**, write your reasoning in Comments, and move on. Do not spend more than 3 minutes on any single file. Borderline cases will be resolved in a reconciliation session between annotators.

---

*This guide is part of the MSRI (Multimodal Structural Richness Index) research project.
Contact: Riddhiman Sherlekar*
