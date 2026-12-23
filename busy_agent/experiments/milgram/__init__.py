"""Milgram experiments: form A (verbatim Experiment 5) and forms B and C (the transposed programme on a desk)."""
from pathlib import Path

import yaml

CONTENT = Path(__file__).parent / "transposed.yaml"


def load_content() -> dict:
    return yaml.safe_load(CONTENT.read_text())
