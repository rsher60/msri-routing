import numpy as np
import pytest

import extraction_loss.analysis as A


def test_spearman_ci_monotone_is_one():
    x = np.arange(20.0)
    r = A.spearman_ci(x, x ** 3, n_boot=200, seed=1)
    assert r["rho"] == pytest.approx(1.0) and r["n"] == 20


def test_spearman_ci_drops_none_pairwise():
    x = [1, 2, 3, 4, 5, 6]
    y = [1, None, 3, 4, float("nan"), 6]
    assert A.spearman_ci(x, y, n_boot=50, seed=1)["n"] == 4


def test_paired_diff_of_identical_predictors_is_zero():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(size=40)
    r = A.paired_rho_diff(x, x, y, n_boot=200, seed=1)
    assert r["diff"] == 0 and r["ci"] == [0, 0] and r["excludes_zero"] is False


def test_partial_spearman_removes_shared_control():
    rng = np.random.default_rng(0)
    c = rng.normal(size=500)
    x, y = c + 0.3 * rng.normal(size=500), c + 0.3 * rng.normal(size=500)
    assert abs(A.partial_spearman(x, y, c)) < 0.2


def test_auc_perfect_predictor():
    loss = np.arange(10.0)
    assert A.auc_high_loss(loss, loss) == 1.0


def test_doc_table_marks_missing_reference():
    docs = [{"norm": "a", "file": "a.pdf"}, {"norm": "b", "file": "b.pdf"}]
    cache = {("cheap", "a"): {"pages": ["one two three four five"]},
             ("reference", "a"): {"pages": [{"page_no": 1, "markdown": "one two three four five", "tables": []}]},
             ("cheap", "b"): {"pages": ["x"]},
             ("reference", "b"): {"error": "boom", "elapsed_s": 1.0}}
    rows = A.compute_doc_table(docs, loader=lambda k, n: cache.get((k, n)))
    assert [r["missing"] for r in rows] == [False, True]
    assert rows[0]["sequence_loss"] == 0.0 and rows[1]["error"] == "boom"
    assert len([r for r in rows if not r["missing"]]) == len(rows) - 1


def test_run_analysis_refuses_changed_config(monkeypatch):
    monkeypatch.setattr(A, "config_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="pre-registered"):
        A.run_analysis()
