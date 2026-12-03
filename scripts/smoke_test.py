"""Fait tourner la chaîne sur 20 segments.

Usage : python scripts/smoke_test.py          (données préparées)
        python scripts/smoke_test.py --fake   (mini-corpus synthétique, sans réseau)
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_split
from src.data.common import SPLITS
from src.data.prepare import prepare

N = 20


def make_fake(root: Path) -> None:
    raw, audio = root / "raw", root / "audio"
    raw.mkdir(parents=True)
    audio.mkdir()
    urls = ["# Talks_URL File_name"]
    for prefix in SPLITS.values():
        talk = f"fake_{prefix}"
        urls.append(f"http://example.invalid {talk}")
        sf.write(audio / f"{talk}.wav", np.zeros(16_000 * 60, dtype="int16"), 16_000)
        spans = [(i, i + 1) for i in range(N)] + [(21, 55)]  # le dernier dépasse 30 s
        for suffix, column in (("", "transcription"), (".en", "translation")):
            order = spans if not suffix else spans[::-1]  # ordre différent exprès
            lines = [f"audio_filename,start_time,end_time,{column}"]
            lines += [f"{talk},{a},{b},{column} {a}" for a, b in order]
            (raw / f"{prefix}{suffix}.csv").write_text("\n".join(lines), encoding="utf-8")
    (raw / "TEDxTN_URLS.txt").write_text("\n".join(urls), encoding="utf-8")


def check_data() -> None:
    for split in SPLITS:
        ds = load_split(split)
        sample = ds.select(range(min(N, len(ds))))
        for row in sample:
            assert row["audio"]["sampling_rate"] == 16_000
            assert row["audio"]["array"].ndim == 1
            assert abs(len(row["audio"]["array"]) / 16_000 - row["duration"]) <= 0.5
            assert row["transcription"] and row["translation"]
            assert 0 < row["duration"] <= 30
        assert "audio" not in load_split(split, with_audio=False).column_names
        print(f"OK données {split} : {len(sample)} segments vérifiés")


# Ajouter ici une fonction par module (ASR, traduction, évaluation) au fil des fusions.
CHECKS = [check_data]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    if p.parse_args().fake:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["TEDXTN_DATA"] = tmp
            make_fake(Path(tmp))
            prepare(download=False)
            row = load_split("train")[3]
            assert row["translation"] == "translation 3", "jointure incorrecte"
            for check in CHECKS:
                check()
    else:
        for check in CHECKS:
            check()
    print("SMOKE TEST OK")
