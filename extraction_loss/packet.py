"""Self-contained HTML packet for the human check of the reference conversion.

The packet must not reveal any score, label, or analysis value.
"""
import base64
import html
import json
from pathlib import Path

import pymupdf

from extraction_loss.extract import load_cached

INSTRUCTIONS = """
<p>For each page, compare the picture on the left with the converted text on the right. Ignore running headers, footers, and page numbers.</p>
<p><b>Missing or garbled lines:</b> count lines of text on the page that are absent on the right, or present but unreadable or out of order.</p>
<p><b>Wrong or missing table cells:</b> for tables only, count cells whose text is wrong or absent; also enter the total number of cells in the page's tables (0 if none).</p>
<p><b>Rating:</b> <i>usable</i> &mdash; nothing that changes the meaning is missing or wrong; <i>minor</i> &mdash; some errors, but someone reading only the right side would still get the page's content right; <i>unusable</i> &mdash; enough is missing or wrong that you could not rely on the right side.</p>
<p><b>Example &mdash; usable:</b> a page of body text where every sentence is on the right in the right order, and only the running header and page number are missing. Missing lines 0, rating <i>usable</i>.</p>
<p><b>Example &mdash; minor:</b> the text is all there, but one table has two cells swapped and a figure caption is missing. Missing lines 1, wrong cells 2, rating <i>minor</i>: a reader of the right side would still get the page right.</p>
<p><b>Example &mdash; unusable:</b> half of a two-column page is missing, or a table's numbers are jumbled so you cannot tell which value belongs to which row. Rating <i>unusable</i>. A page that is mostly a picture with little or no text on the right is <i>usable</i> only if the picture itself has no text in it that matters.</p>
<p>Your answers save automatically in this browser. When all 30 pages are done, click <b>Download results</b> and send the CSV back.</p>
"""

CSS = """
body{font-family:-apple-system,Segoe UI,sans-serif;margin:0;background:#f4f4f2;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 20px;display:flex;gap:20px;align-items:center;z-index:2}
.intro{max-width:900px;margin:20px auto;background:#fff;padding:16px 24px;border:1px solid #ddd}
section.page{background:#fff;margin:24px;border:1px solid #ccc;padding:16px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.cols img{width:100%;border:1px solid #ddd}
.conv{max-height:1100px;overflow:auto;border:1px solid #ddd;padding:8px;font-size:13px}
.conv pre{white-space:pre-wrap;font-family:inherit;margin:0 0 12px}
.conv table{border-collapse:collapse;margin:8px 0;font-size:12px}
.conv td{border:1px solid #999;padding:2px 4px}
.form{display:flex;flex-wrap:wrap;gap:14px;margin-top:12px;align-items:center}
.form input[type=number]{width:70px}
.form textarea{width:100%;height:40px}
.done{color:#1a7f37}
button{font-size:15px;padding:6px 14px}
"""

CSV_JS = r"""
function csvField(v){
  const s = String(v === undefined || v === null ? "" : v);
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}
"""

APP_JS = r"""
const KEY = "conversion_check_v1";
const FIELDS = ["missing_lines","wrong_cells","total_cells","rating","note"];
const PAGES = JSON.parse(document.getElementById("pages-data").textContent);
function load(){ try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch(e){ return {}; } }
function save(state){ localStorage.setItem(KEY, JSON.stringify(state)); }
function refresh(state){
  let n = 0;
  for (const p of PAGES){
    const ok = state[p.page_id] && state[p.page_id].rating;
    if (ok) n++;
    document.getElementById("status-" + p.page_id).textContent = ok ? "done" : "";
  }
  document.getElementById("progress").textContent = n + " of " + PAGES.length + " done";
}
function init(){
  const state = load();
  for (const p of PAGES){
    const s = state[p.page_id] || {};
    for (const f of FIELDS){
      if (f === "rating"){
        for (const el of document.getElementsByName("rating-" + p.page_id)){
          el.checked = (el.value === s.rating);
          el.addEventListener("change", () => { const st = load(); st[p.page_id] = st[p.page_id] || {}; st[p.page_id].rating = el.value; save(st); refresh(st); });
        }
      } else {
        const el = document.getElementById(f + "-" + p.page_id);
        if (s[f] !== undefined) el.value = s[f];
        el.addEventListener("input", () => { const st = load(); st[p.page_id] = st[p.page_id] || {}; st[p.page_id][f] = el.value; save(st); refresh(st); });
      }
    }
  }
  refresh(state);
}
function download(){
  const state = load();
  const lines = [["page_id","file","page_no"].concat(FIELDS).join(",")];
  for (const p of PAGES){
    const s = state[p.page_id] || {};
    lines.push([p.page_id, p.file, p.page_no].concat(FIELDS.map(f => s[f])).map(csvField).join(","));
  }
  const blob = new Blob([lines.join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "conversion_check_results.csv";
  a.click();
}
document.addEventListener("DOMContentLoaded", init);
"""


def _page_png_b64(pdf_path: str, page_no: int) -> str:
    with pymupdf.open(pdf_path) as doc:
        png = doc[page_no - 1].get_pixmap(dpi=110).tobytes("png")
    return base64.b64encode(png).decode()


def _conversion_html(page: dict | None) -> str:
    page = page or {"markdown": "", "tables": []}
    text = "\n".join(l for l in page["markdown"].splitlines() if not l.lstrip().startswith("|")).strip()
    parts = [f"<pre>{html.escape(text)}</pre>"] if text else []
    for grid in page["tables"]:
        rows = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in grid)
        parts.append(f"<table>{rows}</table>")
    return "".join(parts) or "<p><i>(no text extracted)</i></p>"


def _section(i: int, item: dict, ref: dict | None) -> str:
    pid = html.escape(item["page_id"])
    page = None
    if ref and "pages" in ref:
        page = next((p for p in ref["pages"] if p["page_no"] == item["page_no"]), None)
    radios = "".join(f'<label><input type="radio" name="rating-{pid}" value="{v}"> {v}</label>'
                     for v in ("usable", "minor", "unusable"))
    return f"""
<section class="page" id="page-{i}">
  <h3>{i}. {html.escape(item['file'])} &mdash; page {item['page_no']} <span class="done" id="status-{pid}"></span></h3>
  <div class="cols">
    <div><img alt="page image" src="data:image/png;base64,{_page_png_b64(item['path'], item['page_no'])}"></div>
    <div class="conv">{_conversion_html(page)}</div>
  </div>
  <div class="form">
    <label>Missing or garbled lines <input type="number" min="0" id="missing_lines-{pid}"></label>
    <label>Wrong or missing table cells <input type="number" min="0" id="wrong_cells-{pid}"></label>
    <label>Total table cells <input type="number" min="0" id="total_cells-{pid}"></label>
    <span>Rating: {radios}</span>
    <textarea placeholder="Notes (optional)" id="note-{pid}"></textarea>
  </div>
</section>"""


def build_packet(sample: list[dict], out: Path, loader=load_cached) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = [{"page_id": s["page_id"], "file": s["file"], "page_no": s["page_no"]} for s in sample]
    sections = "".join(_section(i, s, loader("reference", s["norm"])) for i, s in enumerate(sample, 1))
    data = json.dumps(meta).replace("</", "<\\/")
    out.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Conversion check</title><style>{CSS}</style></head>
<body>
<header><b>Conversion check</b><span id="progress"></span><button onclick="download()">Download results</button></header>
<div class="intro"><h2>Instructions</h2>{INSTRUCTIONS}</div>
{sections}
<script id="pages-data" type="application/json">{data}</script>
<script id="csvlib">{CSV_JS}</script>
<script>{APP_JS}</script>
</body></html>
""")
    return out


if __name__ == "__main__":
    here = Path(__file__).parent
    sample = json.loads((here / "spotcheck_sample.json").read_text())
    print(build_packet(sample, here / "packet" / "conversion_check.html"))
