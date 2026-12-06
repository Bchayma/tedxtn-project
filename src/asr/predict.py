"""Inférence Whisper : transcription (ASR) ou traduction directe (ST).

Sert à la fois aux baselines zero-shot et aux modèles fine-tunés :
seul l'identifiant du modèle change (ex. "openai/whisper-small" ou
"<org>/tedxtn-asr-whisper-small").
"""
from pathlib import Path

import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.data import load_split
from src.data.common import SAMPLING_RATE

# Le jeton de langue désigne la langue de l'AUDIO, pas celle de la sortie :
# il reste "arabic" aussi pour la traduction vers l'anglais.
LANGUAGE = "arabic"
TASKS = {"transcribe": "transcription", "translate": "translation"}  # tâche -> colonne de référence
MAX_NEW_TOKENS = 225  # Whisper accepte 448 jetons au total ; 225 suffit pour 30 s de parole
PREDICTIONS_DIR = Path("results/predictions")


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str):
    """Charge le processeur et le modèle. fp16 seulement sur GPU NVIDIA :
    divise la mémoire par deux sans perte mesurable à l'inférence."""
    dev = device()
    dtype = torch.float16 if dev == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    return processor, model.to(dev).eval()


@torch.no_grad()
def transcribe(model, processor, ds, task: str = "transcribe", batch_size: int = 8) -> list:
    """Renvoie une hypothèse par segment, dans l'ordre de ds.

    Décodage glouton (num_beams=1) : le même pour la baseline et le modèle
    fine-tuné, pour que la comparaison ne dépende que des poids.
    """
    if task not in TASKS:
        raise ValueError(f"task inconnue : {task!r} (attendu : {list(TASKS)})")
    hyps = []
    for start in range(0, len(ds), batch_size):
        batch = ds[start:start + batch_size]
        arrays = [a["array"] for a in batch["audio"]]
        # Le feature extractor calcule le spectrogramme log-Mel et complète à 30 s.
        feats = processor.feature_extractor(
            arrays, sampling_rate=SAMPLING_RATE, return_tensors="pt").input_features
        feats = feats.to(model.device, dtype=model.dtype)
        ids = model.generate(feats, language=LANGUAGE, task=task,
                             max_new_tokens=MAX_NEW_TOKENS, num_beams=1)
        hyps += [h.strip() for h in processor.batch_decode(ids, skip_special_tokens=True)]
        print(f"\r{min(start + batch_size, len(ds))}/{len(ds)} segments", end="", flush=True)
    print()
    return hyps


def experience_name(model_id: str, task: str, tag: str = "zeroshot") -> str:
    """Ex. ("openai/whisper-small", "transcribe") -> "asr_whisper-small_zeroshot"."""
    prefix = "asr" if task == "transcribe" else "st"
    return f"{prefix}_{model_id.split('/')[-1]}_{tag}"


def predict(model_id: str, split: str, task: str = "transcribe", experience: str = None,
            limit: int = None, batch_size: int = 8, out_dir: Path = PREDICTIONS_DIR) -> Path:
    """Transcrit (ou traduit) un split et écrit le CSV au format commun :
    segment_id,talk_id,split,reference,hypothesis.

    limit : sous-échantillon aléatoire fixe (graine 42) pour les essais rapides ;
    tiré au hasard plutôt que les N premiers, pour couvrir plusieurs talks.
    """
    ds = load_split(split)
    if limit:
        ds = ds.shuffle(seed=42).select(range(min(limit, len(ds))))
    processor, model = load_model(model_id)
    hyps = transcribe(model, processor, ds, task=task, batch_size=batch_size)

    experience = experience or experience_name(model_id, task)
    if limit:
        experience += f"_n{limit}"  # un essai partiel ne doit jamais écraser le vrai fichier
    out = Path(out_dir) / f"{experience}_{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "segment_id": ds["segment_id"],
        "talk_id": ds["talk_id"],
        "split": split,
        "reference": ds[TASKS[task]],
        "hypothesis": hyps,
    }).to_csv(out, index=False, encoding="utf-8")
    print(f"{len(hyps)} prédictions écrites dans {out}")
    return out
