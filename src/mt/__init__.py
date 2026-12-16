"""M4 - Traduction automatique tunisien -> anglais avec NLLB-200 (P5)."""
from .metrics import mt_scores, normalize_en
from .translate import (DEFAULT_MODEL, FINETUNED_MODEL, SRC_LANG, TGT_LANG,
                        device, load_model, save_predictions, translate_text)

__all__ = ["translate_text", "load_model", "save_predictions", "device", "mt_scores",
           "normalize_en", "DEFAULT_MODEL", "FINETUNED_MODEL", "SRC_LANG", "TGT_LANG"]
# Le fine-tuning s'importe à part (dépendances plus lourdes) : from src.mt.train import train
