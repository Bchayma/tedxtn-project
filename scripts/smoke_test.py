"""Fait tourner la chaîne sur 20 segments.

Usage : python scripts/smoke_test.py          (données préparées)
        python scripts/smoke_test.py --fake   (mini-corpus synthétique)
        python scripts/smoke_test.py --fake --no-models   (sans réseau : données seulement)

Les vérifications des modèles téléchargent whisper-tiny (~150 Mo) ;
un autre modèle se choisit avec la variable SMOKE_ASR_MODEL.
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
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


ASR_MODEL = os.environ.get("SMOKE_ASR_MODEL", "openai/whisper-tiny")
PRED_COLUMNS = ["segment_id", "talk_id", "split", "reference", "hypothesis"]


def check_asr() -> None:
    """M2 : predict écrit un CSV au format commun ; train fait 2 pas, évalue et sauvegarde."""
    from src.asr import predict, train

    with tempfile.TemporaryDirectory() as tmp:
        expected = min(N, len(load_split("validation", with_audio=False)))
        out = predict(ASR_MODEL, "validation", limit=N, batch_size=4, out_dir=tmp)
        df = pd.read_csv(out, keep_default_na=False)
        assert list(df.columns) == PRED_COLUMNS, f"colonnes : {list(df.columns)}"
        assert len(df) == expected, f"{len(df)} prédictions pour {expected} segments"
        assert df["segment_id"].is_unique and (df["split"] == "validation").all()
        assert (df["reference"] != "").all()
        print(f"OK ASR predict : {len(df)} prédictions au format commun")

        trainer = train("transcribe", {
            "base_model": ASR_MODEL, "max_steps": 2, "eval_steps": 2, "warmup_steps": 0,
            "batch_size": 2, "train_limit": 4, "eval_limit": 4,
            "output_dir": f"{tmp}/ckpt", "log_dir": tmp})
        assert any("eval_wer" in e for e in trainer.state.log_history), "pas d'évaluation"
        # Le nom des fichiers du processeur change selon la version de transformers :
        # on vérifie qu'il se recharge, ce dont predict() a besoin.
        from transformers import WhisperProcessor
        WhisperProcessor.from_pretrained(f"{tmp}/ckpt/best")
        assert list(Path(tmp).glob("*_log_history.json")), "historique non écrit"
        print("OK ASR train : 2 pas, évaluation et sauvegarde")


# Ajouter ici une fonction par module (ASR, traduction, évaluation) au fil des fusions.
CHECKS = [check_data, check_asr]
NEEDS_MODELS = {check_asr}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--no-models", action="store_true", help="sans téléchargement de modèles")
    args = p.parse_args()
    if args.no_models:
        CHECKS = [c for c in CHECKS if c not in NEEDS_MODELS]
    if args.fake:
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
