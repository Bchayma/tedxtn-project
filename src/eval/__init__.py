"""M5 : évaluation et normalisation.

    from src.eval import normalize, wer, cer, bleu, chrf, score, error_report
"""
from .error_report import error_report
from .metrics import bleu, cer, chrf, wer
from .normalize import normalize
from .score import score

__all__ = ["normalize", "wer", "cer", "bleu", "chrf", "score", "error_report"]
