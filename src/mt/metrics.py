"""Métriques de traduction provisoires, en attendant src/eval (M5).

Mêmes appels sacrebleu que src/asr/train.py (texte brut), plus une version
normalisée : les références anglaises du corpus n'ont ni ponctuation ni
majuscules, alors que NLLB en produit, ce qui pénalise le BLEU brut.
"""
import re
import unicodedata

import sacrebleu

_APOSTROPHES = re.compile(r"['’‘`]")
_SPACES = re.compile(r"\s+")


def normalize_en(text: str) -> str:
    """Minuscules, apostrophes supprimées (don't -> dont), autre ponctuation -> espace."""
    text = _APOSTROPHES.sub("", str(text).lower())
    text = "".join(" " if unicodedata.category(c).startswith("P") or unicodedata.category(c).startswith("S")
                   else c for c in text)
    return _SPACES.sub(" ", text).strip()


def mt_scores(refs: list[str], hyps: list[str]) -> dict:
    """BLEU et chrF de corpus, bruts et normalisés."""
    refs = [str(r) for r in refs]
    hyps = [str(h) for h in hyps]
    refs_n = [normalize_en(r) for r in refs]
    hyps_n = [normalize_en(h) for h in hyps]
    return {
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
        "bleu_norm": round(sacrebleu.corpus_bleu(hyps_n, [refs_n]).score, 2),
        "chrf_norm": round(sacrebleu.corpus_chrf(hyps_n, [refs_n]).score, 2),
    }
