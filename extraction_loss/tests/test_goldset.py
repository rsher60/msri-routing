from collections import Counter
from pathlib import Path

from extraction_loss.goldset import load_eval_set

R = Path(__file__).resolve().parents[2]


def test_eval_set_is_the_papers_n90():
    docs = load_eval_set(R)
    assert len(docs) == 90
    assert Counter(d["gold_tier"] for d in docs) == {1: 5, 2: 15, 3: 21, 4: 23, 5: 26}


def test_partly_scanned_and_paths():
    docs = load_eval_set(R)
    assert sum(d["scanned_page_fraction"] >= 0.1 for d in docs) == 2
    assert all(d["path"].exists() for d in docs)


def test_vlm_tiers_match_paper_n87():
    docs = load_eval_set(R)
    assert sum(d["vlm_tier"] is not None for d in docs) == 87
