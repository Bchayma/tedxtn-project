"""Traduction tunisien (aeb_Arab) -> anglais (eng_Latn) avec NLLB-200."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
FINETUNED_MODEL = "tedxtn-groupe-igl5/tedxtn-mt-nllb-600m"
SRC_LANG, TGT_LANG = "aeb_Arab", "eng_Latn"
CSV_COLUMNS = ["segment_id", "talk_id", "split", "reference", "hypothesis", "source"]


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id: str = DEFAULT_MODEL, token: str | None = None, dev: str | None = None):
    """Renvoie (model, tokenizer). Le modèle est en fp32 : NLLB donne des NaN en fp16."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang=SRC_LANG, tgt_lang=TGT_LANG, token=token)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, token=token)
    return model.float().to(dev or device()).eval(), tokenizer


@torch.no_grad()
def translate_text(model, tokenizer, texts: list[str], batch_size: int = 32,
                   num_beams: int = 4, max_length: int = 128) -> list[str]:
    """Traduit une liste de phrases tunisiennes en anglais, dans le même ordre."""
    tokenizer.src_lang = SRC_LANG
    tgt_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    texts = [str(t) if str(t).strip() else "." for t in texts]   # NLLB n'aime pas les entrées vides
    order = np.argsort([len(t) for t in texts])[::-1]            # tri par longueur : moins de padding
    dev = next(model.parameters()).device
    outputs = []
    for i in range(0, len(order), batch_size):
        batch = [texts[j] for j in order[i:i + batch_size]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length).to(dev)
        gen = model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=num_beams,
                             max_new_tokens=max_length)
        outputs += tokenizer.batch_decode(gen, skip_special_tokens=True)
    result = [""] * len(texts)
    for k, j in enumerate(order):
        result[j] = outputs[k].strip()
    return result


def save_predictions(df: pd.DataFrame, hypotheses: list[str], experiment: str, split: str,
                     out_dir: str | Path = "results/predictions",
                     sources: list[str] | None = None) -> Path:
    """Écrit <out_dir>/<experiment>_<split>.csv au format commun
    segment_id,talk_id,split,reference,hypothesis (+ source, texte tunisien donné à NLLB).
    `df` doit avoir les colonnes segment_id, talk_id, translation (et transcription)."""
    out = pd.DataFrame({
        "segment_id": df["segment_id"].values,
        "talk_id": df["talk_id"].values,
        "split": split,
        "reference": df["translation"].values,
        "hypothesis": hypotheses,
        "source": sources if sources is not None else df["transcription"].values,
    })[CSV_COLUMNS]
    path = Path(out_dir) / f"{experiment}_{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")
    return path
