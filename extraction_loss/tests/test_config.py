from extraction_loss.config import load_config, config_sha256


def test_config_frozen_values():
    cfg = load_config()
    assert cfg["bootstrap_seed"] == 20261205
    assert cfg["ngram_n"] == 4
    assert cfg["spotcheck"]["accept_min_pages"] == 24
    assert len(config_sha256()) == 64
