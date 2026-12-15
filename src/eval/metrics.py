"""Métriques au niveau du corpus (M5).

Toutes les fonctions ont la signature validée dans le README :
    metrique(refs: list[str], hyps: list[str]) -> float

- WER / CER (jiwer) : taux d'erreur, en %, plus bas = mieux. Utilisés pour
  l'ASR (notebook 01).
- BLEU / chrF (sacrebleu) : en %, plus haut = mieux. Utilisés pour la
  traduction (notebook 02).

Les scores sont calculés au niveau du CORPUS (toutes les erreurs
additionnées puis divisées par le total), pas en moyennant des scores par
phrase : c'est la convention des articles, et celle de l'article TEDxTN.

Ces fonctions ne normalisent pas le texte : c'est `score.py` qui décide
d'appliquer ou non `normalize` avant de les appeler.
"""
import jiwer
import sacrebleu


def _check(refs, hyps):
    """Vérifie que les deux listes sont alignées (même longueur, non vides)."""
    refs, hyps = list(refs), list(hyps)
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} références mais {len(hyps)} hypothèses")
    if not refs:
        raise ValueError("listes vides")
    # Une valeur manquante (NaN pandas, None) devient une chaîne vide.
    clean = lambda xs: ["" if x is None or x != x else str(x) for x in xs]
    return clean(refs), clean(hyps)


def _drop_empty_refs(refs, hyps):
    """jiwer ne sait pas diviser par une référence vide : on retire ces
    segments (ils n'ont aucun mot à reconnaître). score.py en affiche le
    nombre pour que ce ne soit pas silencieux."""
    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    return [r for r, _ in pairs], [h for _, h in pairs]


def wer(refs, hyps) -> float:
    """Word Error Rate en % : (substitutions + suppressions + insertions) / mots de la référence."""
    refs, hyps = _drop_empty_refs(*_check(refs, hyps))
    return 100 * jiwer.wer(refs, hyps)


def cer(refs, hyps) -> float:
    """Character Error Rate en % : même calcul que le WER, mais par caractère.
    Plus indulgent que le WER pour l'arabe, où un seul caractère faux
    (préfixe, voyelle longue) rend tout le mot faux."""
    refs, hyps = _drop_empty_refs(*_check(refs, hyps))
    return 100 * jiwer.cer(refs, hyps)


def bleu(refs, hyps) -> float:
    """BLEU sacrebleu (tokenisation 13a par défaut), une référence par segment.
    Paramètres identiques à ceux du notebook M3, pour que les chiffres
    concordent."""
    refs, hyps = _check(refs, hyps)
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def chrf(refs, hyps) -> float:
    """chrF sacrebleu (n-grammes de caractères). Moins sévère que BLEU avec
    les variantes de forme d'un mot (pluriel, conjugaison)."""
    refs, hyps = _check(refs, hyps)
    return sacrebleu.corpus_chrf(hyps, [refs]).score
