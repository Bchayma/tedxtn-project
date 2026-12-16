"""M4 - Lance une configuration de traduction et écrit le CSV au format commun.

Exemples :
  python scripts/run_mt.py --config zeroshot
  python scripts/run_mt.py --config finetuned --train --push        # fine-tune puis traduit
  python scripts/run_mt.py --config finetuned                       # modèle déjà sur le Hub
  python scripts/run_mt.py --config cascade --asr-csv results/predictions/asr_whisper-small_finetuned_test.csv
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_split  # noqa: E402
from src.mt import (DEFAULT_MODEL, FINETUNED_MODEL, load_model, mt_scores,  # noqa: E402
                    save_predictions, translate_text)

EXPERIMENTS = {"zeroshot": "mt_nllb-600m_zeroshot", "finetuned": "mt_nllb-600m_finetuned"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=["zeroshot", "finetuned", "cascade"], required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--model", default=None, help="modèle NLLB (par défaut selon --config)")
    p.add_argument("--asr-csv", default=None, help="CSV de l'ASR (colonnes segment_id, hypothesis)")
    p.add_argument("--asr-tag", default="asrft", help="tag du nom d'expérience cascade (asrft, asrzeroshot...)")
    p.add_argument("--train", action="store_true", help="fine-tuner NLLB avant de traduire")
    p.add_argument("--push", action="store_true", help="publier le modèle fine-tuné sur le Hub")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", default="results/predictions")
    a = p.parse_args()
    token = os.environ.get("HF_TOKEN")

    df = load_split(a.split, with_audio=False).to_pandas()
    model_id = a.model or (DEFAULT_MODEL if a.config == "zeroshot" else FINETUNED_MODEL)

    if a.train:
        from src.mt.train import train
        _, best_dir = train(load_split("train", with_audio=False).to_pandas(),
                            load_split("validation", with_audio=False).to_pandas(),
                            {"push_to_hub": a.push}, token=token)
        model_id = a.model or str(best_dir)

    if a.config == "cascade":
        if not a.asr_csv:
            p.error("--asr-csv est obligatoire pour --config cascade")
        asr = pd.read_csv(a.asr_csv)
        m = dict(zip(asr["segment_id"].astype(str), asr["hypothesis"].fillna("").astype(str)))
        missing = (~df["segment_id"].astype(str).isin(m)).sum()
        if missing:
            print(f"ATTENTION : {missing} segments absents du CSV ASR (traduits à partir d'un texte vide)")
        sources = [m.get(s, "") for s in df["segment_id"].astype(str)]
        experiment = f"cascade_nllb-600m_{a.asr_tag}"
    else:
        sources = df["transcription"].astype(str).tolist()
        experiment = EXPERIMENTS[a.config]

    model, tokenizer = load_model(model_id, token=token)
    hyps = translate_text(model, tokenizer, sources, batch_size=a.batch_size)
    path = save_predictions(df, hyps, experiment, a.split, a.out_dir, sources=sources)
    print("écrit :", path)
    print(mt_scores(df["translation"].tolist(), hyps))


if __name__ == "__main__":
    main()
