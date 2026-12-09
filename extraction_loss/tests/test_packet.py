import json
import re
import subprocess
from pathlib import Path

import pytest

from extraction_loss.goldset import load_eval_set
from extraction_loss.packet import build_packet

R = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def html(tmp_path_factory):
    doc = min((d for d in load_eval_set(R) if d["path"].suffix == ".pdf" and d["total_pages"] >= 2), key=lambda d: d["path"].stat().st_size)
    sample = [{"page_id": f"{doc['norm']}#p1", "norm": doc["norm"], "file": doc["file"], "path": str(doc["path"]), "page_no": 1},
              {"page_id": f"{doc['norm']}#p2", "norm": doc["norm"], "file": doc["file"], "path": str(doc["path"]), "page_no": 2}]
    ref = {"pages": [{"page_no": 1, "markdown": "Intro text\n\n| a | b |\n|---|---|\n| 1 | 2 |", "tables": [[["a", "b"], ["1", "2"]]]},
                     {"page_no": 2, "markdown": "", "tables": []}]}
    out = build_packet(sample, tmp_path_factory.mktemp("p") / "check.html", loader=lambda k, n: ref)
    return out.read_text()


def test_one_section_per_page_with_embedded_image(html):
    assert html.count('<section class="page"') == 2
    assert html.count("data:image/png;base64,") == 2


def test_no_scores_or_labels_leak(html):
    visible = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", html)  # image bytes can spell anything
    assert not re.search(r"msri|loss|gold", visible, re.IGNORECASE)


def test_empty_page_and_tables_render(html):
    assert "(no text extracted)" in html
    assert "<table" in html and "Intro text" in html
    assert "|---|" not in html  # markdown table block removed from the text panel


def test_saves_and_downloads(html):
    assert "localStorage" in html and "Download results" in html


def test_csv_escaping_in_browser_code(html):
    js = re.search(r'<script id="csvlib">(.*?)</script>', html, re.S).group(1)
    probe = js + '\nconsole.log(JSON.stringify([csvField("plain"), csvField(\'a, "b"\\nc\'), csvField(3)]));'
    out = subprocess.run(["node", "-e", probe], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["plain", '"a, ""b""\nc"', "3"]


def test_instructions_include_worked_example_of_each_rating(html):
    intro = html.split('<div class="intro">', 1)[1].split("</div>", 1)[0]
    for rating in ("usable", "minor", "unusable"):
        assert f"Example &mdash; {rating}" in intro
