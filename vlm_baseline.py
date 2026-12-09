"""
vlm_baseline.py

Future-work item #2 (research_explanantion.md / msri_paper.md §9): an LLM/vision-model
baseline. Feeds rendered document pages + the rubric to a VLM as a zero-shot annotator
(NOT a judge-a-response evaluator -- there is no candidate response here, the VLM scores
the document directly, exactly like A1/A2/A3 did), and evaluates it against the same
n=88 gold set and metrics (weighted kappa, Spearman) used for MSRI and the naive
baselines in Table 4.

Usage
-----
1. Render pages (no API key needed, safe to run any time):
     python3 vlm_baseline.py render --pages 3

2. Score with a VLM (needs an API key -- see --provider):
     ANTHROPIC_API_KEY=... python3 vlm_baseline.py score --provider anthropic --model claude-haiku-4-5-20251001
     OPENAI_API_KEY=...    python3 vlm_baseline.py score --provider openai --model gpt-4o-mini
     XAI_API_KEY=...       python3 vlm_baseline.py score --provider xai --model qwen/qwen3.6-27b
                           # NOTE: --provider xai actually calls Groq's endpoint (api.groq.com),
                           # not x.ai's -- see _call_xai's docstring for why.

3. Compute metrics against gold + emit the Table 4 row:
     python3 vlm_baseline.py metrics

Design choices (flagged, not hidden)
-------------------------------------
- Page selection: first 3 pages by default (--pages), not a spread across the document.
  This matches the page-1-centric instruction this script was commissioned under, but is
  a real handicap for long, tail-heavy documents (e.g. a 128-page 10-K where the dense
  tables are on pages 40-100, not the cover page) relative to what the human annotators
  saw (they viewed the whole document for 60-90s each). Reported as a limitation, not
  smoothed over -- see the "known bias" note printed by `metrics`.
- No LOO/quantile calibration is applied to the VLM's output. Unlike overall_msri, the
  VLM directly emits an integer 1-5 tier zero-shot; there is nothing to calibrate.
"""
import argparse
import base64
import io
import json
import os
import re
import time
from collections import Counter

import numpy as np
import openpyxl

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

_HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(_HERE, "annotator_scores.xlsx")
MSRI = os.path.join(_HERE, "msri_results_2026-08-16.json")
DOCS_DIR = os.path.join(_HERE, "documents")
PAGES_DIR = os.path.join(_HERE, "vlm_pages")
RESULTS_PATH = os.path.join(_HERE, "vlm_baseline_results.json")

RUBRIC = """Tier 1 (Flat/Linear): Clean, single-column text. No tables or figures.
Tier 2 (Lightly Segmented): Two-column layout, simple lists, 1-3 small figures, 1-2 basic tables.
Tier 3 (Moderate Layouts): Dense multi-page tables, multiple charts per page, mixed hierarchy.
Tier 4 (High Structural Deficit): Scanned document, handwriting, or degraded text.
Tier 5 (Extreme/Chaotic): Blueprints, circuit schematics, nested tables, spatial layouts."""

SYSTEM_PROMPT = f"""You are an expert document structure evaluator. Analyze the layout of the provided document page(s) and assign a Structural Complexity Tier from 1 to 5 based on this rubric:

{RUBRIC}

Evaluate ONLY layout and visual complexity, NOT text difficulty.

Return ONLY a JSON object with this exact schema:
{{"reasoning": "<1 sentence rationale>", "predicted_tier": <integer 1-5>}}"""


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


def eval_set():
    """Reproduce the exact 88-document evaluation set used throughout the paper."""
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    vin = load_sheet(wb["A1"])
    suc = load_sheet(wb["A2"])
    common_h = sorted(set(vin) & set(suc))
    gold_cont = {f: (vin[f] + suc[f]) / 2.0 for f in common_h}
    gold_int = {f: clamp5(gold_cont[f]) for f in common_h}

    mj = json.load(open(MSRI))
    feats = set()
    for r in mj:
        if r.get("overall_msri") and "factor_contributions" in r:
            feats.add(norm(r["file"]))

    docs = sorted(set(gold_cont) & feats)
    norm_to_real = {norm(f): f for f in os.listdir(DOCS_DIR)}
    return [(d, norm_to_real.get(d), gold_int[d], gold_cont[d]) for d in docs]


def weighted_kappa(y1, y2):
    y1 = np.asarray(y1); y2 = np.asarray(y2)
    labels = sorted(set(y1.tolist()) | set(y2.tolist()))
    k = len(labels)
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


# ---------------------------------------------------------------- render ----
def cmd_render(args):
    if fitz is None:
        raise SystemExit("PyMuPDF not installed: pip install pymupdf")
    os.makedirs(PAGES_DIR, exist_ok=True)
    docs = eval_set()
    print(f"Rendering {args.pages} page(s)/doc via '{args.strategy}' sampling for {len(docs)} documents -> {PAGES_DIR}")
    zoom = args.dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    def page_indices(n_total, budget, strategy):
        """0-indexed page numbers to sample for a document with n_total pages."""
        if n_total <= budget:
            return list(range(n_total))
        if strategy == "first":
            return list(range(budget))
        # "spread": evenly spaced across the whole document, always including
        # page 1 -- fixes the cover-page-only bias of "first" at the SAME
        # total page-call budget (no extra compute vs. "first"). See
        # research_explanantion.md SS7.9 for why "first" was replaced.
        return sorted(set(round(i * (n_total - 1) / (budget - 1)) for i in range(budget)))

    manifest = []
    for norm_name, real_name, gold_i, gold_c in docs:
        if real_name is None:
            print(f"  [skip, no source file] {norm_name}")
            continue
        path = os.path.join(DOCS_DIR, real_name)
        out_dir = os.path.join(PAGES_DIR, norm_name)
        os.makedirs(out_dir, exist_ok=True)
        page_files = []
        try:
            ext = os.path.splitext(real_name.lower())[1]
            if ext in (".pdf",):
                doc = fitz.open(path)
                idxs = page_indices(doc.page_count, args.pages, args.strategy)
                for i in idxs:
                    pix = doc[i].get_pixmap(matrix=mat)
                    fp = os.path.join(out_dir, f"page{i+1}.jpg")
                    pix.pil_save(fp, format="JPEG", quality=82) if hasattr(pix, "pil_save") else pix.save(fp)
                    page_files.append(fp)
                doc.close()
            else:
                # image file (scanned-*.jpg etc.) -- single "page"
                fp = os.path.join(out_dir, "page1.jpg")
                from PIL import Image
                im = Image.open(path).convert("RGB")
                im.thumbnail((1600, 1600))
                im.save(fp, format="JPEG", quality=82)
                page_files.append(fp)
        except Exception as e:
            print(f"  [FAILED] {real_name}: {type(e).__name__}: {e}")
            continue

        manifest.append({
            "norm": norm_name, "file": real_name, "gold_int": gold_i, "gold_cont": gold_c,
            "pages": page_files,
        })
        print(f"  {real_name} -> {len(page_files)} page(s)")

    json.dump(manifest, open(os.path.join(PAGES_DIR, "manifest.json"), "w"), indent=2)
    print(f"\nWrote {len(manifest)} document manifests -> {os.path.join(PAGES_DIR, 'manifest.json')}")
    if args.strategy == "first":
        print("Known bias: first-N-pages only, not a full-document scan like the human annotators did.")
    else:
        print("Spread sampling: still a sample, not a full-document scan, but no longer cover-page-only.")


# ----------------------------------------------------------------- score ----
def _img_b64(path):
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("ascii")


def _call_anthropic(model, page_files, api_key):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    content = []
    for p in page_files:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": _img_b64(p)},
        })
    content.append({"type": "text", "text": "Score this document's structural complexity per the system instructions. Return only the JSON object."})
    t0 = time.perf_counter()
    resp = client.messages.create(
        model=model, max_tokens=300, temperature=0.0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    elapsed = time.perf_counter() - t0
    text = "".join(b.text for b in resp.content if b.type == "text")
    usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
    return text, elapsed, usage


def _call_ollama_single(model, image_path, host="http://localhost:11434"):
    """One image per call. A 3B model run through Ollama does not reliably hold
    multiple full-resolution page images in a 4096-token context (measured: 3
    images alone push the prompt to ~4250 tokens, over the default window) and
    tends to answer conversationally instead of emitting JSON when it does fit.
    Single-image calls were reliable in testing; see cmd_score for the
    per-page-then-max aggregation this implies."""
    import urllib.request
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Score this document page.", "images": [_img_b64(image_path)]},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 250},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    elapsed = time.perf_counter() - t0
    text = resp["message"]["content"]
    usage = {
        "input_tokens": resp.get("prompt_eval_count", 0),
        "output_tokens": resp.get("eval_count", 0),
    }
    return text, elapsed, usage


def _call_openai_compatible(model, page_files, api_key, base_url=None, max_tokens=300, extra_kwargs=None):
    """Shared path for any OpenAI Chat Completions-compatible API (OpenAI itself,
    and xAI's Grok, which exposes the same request/response shape at a different
    base_url -- see https://docs.x.ai/docs/api-reference)."""
    import openai
    client = openai.OpenAI(api_key=api_key, base_url=base_url)
    content = [{"type": "text", "text": "Score this document's structural complexity per the system instructions. Return only the JSON object."}]
    for p in page_files:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_img_b64(p)}"}})
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model, temperature=0.0, max_tokens=max_tokens,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
        **(extra_kwargs or {}),
    )
    elapsed = time.perf_counter() - t0
    text = resp.choices[0].message.content
    usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
    return text, elapsed, usage


def _call_openai(model, page_files, api_key):
    return _call_openai_compatible(model, page_files, api_key, base_url=None)


def _call_xai(model, page_files, api_key):
    """NOTE ON NAMING: this reads XAI_API_KEY and is invoked via --provider xai,
    but actually points at Groq's endpoint, not x.ai's. This mirrors an existing
    convention the user already uses in another project (same misleading name,
    same key, same base_url) -- kept for cross-project consistency rather than
    "corrected" to point at the real xAI API. If you ever want the REAL xAI
    Grok API instead, change base_url to https://api.x.ai/v1.

    reasoning_effort="none": this account's only vision-capable model
    (qwen/qwen3.6-27b) is a reasoning model that by default emits a
    <think>...</think> block before the JSON answer (~1600 tokens observed).
    This account's Groq tier caps at 8000 tokens/minute (TPM), and the rate
    limiter appears to reserve against max_tokens, not actual usage -- so a
    thinking response blows the budget even one call at a time. Disabling
    reasoning drops usage to ~2100 total tokens/call and keeps responses
    pure JSON (no <think> block to strip).

    Retries on 429s: this account's TPM budget is tight enough that back-to-back
    docs still collide with the rolling per-minute window even at ~2100
    tokens/call. Groq's error message includes a "try again in Xs" hint --
    honor it (plus a small margin) rather than failing the document outright."""
    max_retries = 6
    for attempt in range(max_retries):
        try:
            return _call_openai_compatible(model, page_files, api_key,
                                            base_url="https://api.groq.com/openai/v1", max_tokens=300,
                                            extra_kwargs={"reasoning_effort": "none"})
        except Exception as e:
            msg = str(e)
            is_rate_limit = "rate_limit_exceeded" in msg or "429" in msg
            if is_rate_limit and attempt < max_retries - 1:
                m = re.search(r"try again in ([0-9.]+)s", msg)
                wait = float(m.group(1)) + 1.0 if m else 5.0
                time.sleep(wait)
                continue
            raise


def cmd_score(args):
    manifest_path = os.path.join(PAGES_DIR, "manifest.json")
    if not os.path.exists(manifest_path):
        raise SystemExit("Run `render` first.")
    manifest = json.load(open(manifest_path))
    results_path = args.out or RESULTS_PATH

    if args.provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise SystemExit("Set ANTHROPIC_API_KEY in your environment.")
        call = lambda pages: _call_anthropic(args.model, pages, api_key)
    elif args.provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("Set OPENAI_API_KEY in your environment.")
        call = lambda pages: _call_openai(args.model, pages, api_key)
    elif args.provider == "xai":
        api_key = os.environ.get("XAI_API_KEY")
        if not api_key:
            raise SystemExit("Set XAI_API_KEY in your environment.")
        call = lambda pages: _call_xai(args.model, pages, api_key)
    elif args.provider == "ollama":
        call = None  # handled per-page below
    else:
        raise SystemExit(f"Unknown provider {args.provider}")

    def _parse(text):
        t = text.strip()
        if "</think>" in t:
            # Reasoning models (e.g. Groq's qwen/qwen3.6-27b) emit a
            # <think>...</think> block before the JSON answer.
            t = t.split("</think>", 1)[1].strip()
        if t.startswith("```"):
            t = t.strip("`").lstrip("json").strip()
        return json.loads(t)

    results = []
    if os.path.exists(results_path):
        results = json.load(open(results_path))
    done = {r["norm"] for r in results if r.get("predicted_tier") is not None}

    for i, doc in enumerate(manifest):
        if doc["norm"] in done:
            continue
        print(f"[{i+1}/{len(manifest)}] {doc['file']} ...", end=" ", flush=True)
        try:
            if args.provider in ("ollama", "xai"):
                # one call per sampled page; aggregate by max tier (most
                # complex page seen is the strongest evidence of what the
                # document contains -- see module docstring). For "xai" this
                # is also a hard requirement, not just a consistency choice:
                # sending all 3 sampled pages in one request blows past this
                # Groq tier's 8000 TPM cap (measured: ~9000 tokens for 3
                # images in one call).
                per_page = []
                total_elapsed = 0.0
                total_usage = {"input_tokens": 0, "output_tokens": 0}
                for pf in doc["pages"]:
                    if args.provider == "ollama":
                        text, elapsed, usage = _call_ollama_single(args.model, pf)
                    else:
                        text, elapsed, usage = call([pf])
                    parsed = _parse(text)
                    per_page.append({"page": os.path.basename(pf), "tier": int(parsed["predicted_tier"]),
                                      "reasoning": parsed.get("reasoning", "")})
                    total_elapsed += elapsed
                    total_usage["input_tokens"] += usage["input_tokens"]
                    total_usage["output_tokens"] += usage["output_tokens"]
                tier = max(p["tier"] for p in per_page)
                results.append({
                    "norm": doc["norm"], "file": doc["file"],
                    "gold_int": doc["gold_int"], "gold_cont": doc["gold_cont"],
                    "predicted_tier": tier, "per_page": per_page,
                    "elapsed_seconds": round(total_elapsed, 3), "usage": total_usage,
                    "provider": args.provider, "model": args.model,
                })
                print(f"tier={tier} (max of {[p['tier'] for p in per_page]}, {total_elapsed:.1f}s)")
            else:
                text, elapsed, usage = call(doc["pages"])
                parsed = _parse(text)
                tier = int(parsed["predicted_tier"])
                results.append({
                    "norm": doc["norm"], "file": doc["file"],
                    "gold_int": doc["gold_int"], "gold_cont": doc["gold_cont"],
                    "predicted_tier": tier, "reasoning": parsed.get("reasoning", ""),
                    "elapsed_seconds": round(elapsed, 3), "usage": usage,
                    "provider": args.provider, "model": args.model,
                })
                print(f"tier={tier} ({elapsed:.1f}s)")
        except Exception as e:
            print(f"FAILED: {type(e).__name__}: {e}")
            results.append({"norm": doc["norm"], "file": doc["file"], "error": str(e),
                             "gold_int": doc["gold_int"], "gold_cont": doc["gold_cont"],
                             "predicted_tier": None})
        json.dump(results, open(results_path, "w"), indent=2)

    print(f"\nWrote {results_path}")


# --------------------------------------------------------------- metrics ----
def cmd_metrics(args):
    results_path = args.out or RESULTS_PATH
    if not os.path.exists(results_path):
        raise SystemExit(f"Run `score` first ({results_path} not found).")
    raw_results = [r for r in json.load(open(results_path)) if r.get("predicted_tier") is not None]

    # Re-derive gold fresh from the CURRENT xlsx rather than trusting each
    # result's stored gold_int/gold_cont -- those are a snapshot from whenever
    # `score` ran, and gold labels can be revised afterward (e.g. annotator
    # reconciliation). A doc dropped from the current gold set (e.g. marked
    # NA on reconciliation) is excluded here even if it was scored earlier.
    current_gold = {norm_name: (gi, gc) for norm_name, _, gi, gc in eval_set()}
    results, dropped = [], []
    for r in raw_results:
        if r["norm"] in current_gold:
            gi, gc = current_gold[r["norm"]]
            results.append({**r, "gold_int": gi, "gold_cont": gc})
        else:
            dropped.append(r["file"])

    n = len(results)
    if n == 0:
        raise SystemExit("No scored documents with current gold labels.")
    if dropped:
        print(f"  NOTE: {len(dropped)} previously-scored doc(s) no longer in the gold set "
              f"(dropped/reconciled away), excluded from metrics: {dropped}")

    gold_int = [r["gold_int"] for r in results]
    gold_cont = [r["gold_cont"] for r in results]
    pred = [r["predicted_tier"] for r in results]

    kw = weighted_kappa(gold_int, pred)
    sp = spearman(pred, gold_cont)

    latencies = [r["elapsed_seconds"] for r in results if "elapsed_seconds" in r]
    in_tok = sum(r["usage"]["input_tokens"] for r in results if "usage" in r)
    out_tok = sum(r["usage"]["output_tokens"] for r in results if "usage" in r)

    print(f"\n{'='*64}")
    print(f"  VLM zero-shot baseline  (n={n} of {len(current_gold)})")
    print(f"{'='*64}")
    print(f"  Weighted kappa vs gold : {kw:.3f}")
    print(f"  Spearman rho           : {sp:.3f}")
    if latencies:
        print(f"  Latency/doc (median)   : {np.median(latencies):.2f}s")
        print(f"  Latency/doc (mean)     : {np.mean(latencies):.2f}s")
    print(f"  Total input tokens     : {in_tok}")
    print(f"  Total output tokens    : {out_tok}")
    print(f"\n  NOTE: page-1-only (or first-N) rendering is a real handicap for long,")
    print(f"  tail-heavy documents relative to what human annotators saw (full document,")
    print(f"  60-90s each). Report this alongside the number, not as a footnote.")

    out = {
        "n": n, "weighted_kappa": round(kw, 4), "spearman": round(sp, 4),
        "median_latency_s": round(float(np.median(latencies)), 3) if latencies else None,
        "mean_latency_s": round(float(np.mean(latencies)), 3) if latencies else None,
        "total_input_tokens": in_tok, "total_output_tokens": out_tok,
    }
    if args.out:
        metrics_name = os.path.splitext(os.path.basename(results_path))[0] + "_metrics.json"
    else:
        metrics_name = "vlm_baseline_metrics.json"
    metrics_path = os.path.join(_HERE, metrics_name)
    json.dump(out, open(metrics_path, "w"), indent=2)
    print(f"\n  Wrote {metrics_name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("render")
    pr.add_argument("--pages", type=int, default=3)
    pr.add_argument("--dpi", type=int, default=110)
    pr.add_argument("--strategy", choices=["first", "spread"], default="spread")
    pr.set_defaults(func=cmd_render)

    ps = sub.add_parser("score")
    ps.add_argument("--provider", choices=["anthropic", "openai", "xai", "ollama"], required=True)
    ps.add_argument("--model", required=True)
    ps.add_argument("--out", default=None,
                     help="Results JSON path (default: vlm_baseline_results.json, shared across "
                          "providers unless overridden -- pass a distinct path per provider/model "
                          "to avoid the 'already scored' skip-check colliding across runs).")
    ps.set_defaults(func=cmd_score)

    pm = sub.add_parser("metrics")
    pm.add_argument("--out", default=None, help="Results JSON path to read (must match the `score` run's --out).")
    pm.set_defaults(func=cmd_metrics)

    args = p.parse_args()
    args.func(args)
