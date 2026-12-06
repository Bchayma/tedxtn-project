"""Chemins et constantes. La racine des données se change avec TEDXTN_DATA."""
import os
from pathlib import Path

REPO_ID = "fbougares/TEDxTN"
SAMPLING_RATE = 16_000
MIN_DURATION = 0.1
MAX_DURATION = 30.0  # fenêtre d'entrée de Whisper
# nom public du split -> préfixe des CSV du dépôt
SPLITS = {"train": "train", "validation": "dev", "test": "test"}


def data_root() -> Path:
    return Path(os.environ.get("TEDXTN_DATA", "data"))
