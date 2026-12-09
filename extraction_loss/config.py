"""Frozen, pre-registered analysis configuration."""
import hashlib
import json
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("analysis_config.json")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def config_sha256() -> str:
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
