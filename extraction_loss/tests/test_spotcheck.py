import csv
from collections import Counter
from pathlib import Path

import pytest

from extraction_loss.config import load_config
from extraction_loss.extract import load_cached
from extraction_loss.goldset import load_eval_set
from extraction_loss.spotcheck import acceptance, draw_sample

R = Path(__file__).resolve().parents[2]
CFG = load_config()


@pytest.fixture(scope="module")
def ev():
    return load_eval_set(R)


@pytest.fixture(scope="module")
def sample(ev):
    return draw_sample(ev, CFG)


def test_sample_shape_and_strata(ev, sample):
    tiers = {d["norm"]: d["gold_tier"] for d in ev}
    docs = {s["norm"] for s in sample}
    assert len(sample) == 30 and len(docs) == 15
    assert Counter(tiers[n] for n in docs) == {t: 3 for t in range(1, 6)}
    assert len({s["page_id"] for s in sample}) == 30


def test_sample_forced_and_quota(ev, sample):
    docs = {s["norm"] for s in sample}
    partly = {d["norm"] for d in ev if d["scanned_page_fraction"] >= 0.1}
    assert partly <= docs
    files = {s["file"] for s in sample}
    assert sum(f.lower().startswith(("10k", "pb-")) for f in files) >= 3


def test_partly_scanned_docs_get_one_page_of_each_kind(ev, sample):
    partly = {d["norm"] for d in ev if d["scanned_page_fraction"] >= 0.1}
    for n in partly:
        pages = load_cached("cheap", n)["pages"]
        words = sorted(len(pages[s["page_no"] - 1].split()) for s in sample if s["norm"] == n)
        assert words[0] < 5 <= words[1]


def test_sample_is_deterministic(ev, sample):
    assert draw_sample(ev, CFG) == sample


def _write_csv(path, n_ok, n=30):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page_id", "file", "page_no", "missing_lines", "wrong_cells", "total_cells", "rating", "note"])
        for i in range(n):
            w.writerow([f"10k-x#p{i}", "10k-x.pdf", i + 1, 0, 0, 0,
                        ["usable", "minor"][i % 2] if i < n_ok else "unusable", 'a, "b"'])


def test_acceptance_threshold(tmp_path):
    _write_csv(tmp_path / "a.csv", 24)
    _write_csv(tmp_path / "b.csv", 23)
    a, b = acceptance(tmp_path / "a.csv", CFG), acceptance(tmp_path / "b.csv", CFG)
    assert (a["n_pages"], a["n_ok"], a["accepted"]) == (30, 24, True)
    assert (b["n_ok"], b["accepted"]) == (23, False)
    assert a["by_family"]["10k"] == {"n": 30, "ok": 24}
