"""Analyse des erreurs d'une expérience (M5).

Utilisation :

    from src.eval import error_report
    rep = error_report("results/predictions/st_whisper-small_finetuned_test.csv")
    rep["summary"]        # S / I / D et hallucinations
    rep["confusions"]     # paires (mot attendu -> mot produit) les plus fréquentes
    rep["by_talk"]        # score par talk
    rep["examples"]       # meilleurs et pires segments, à commenter dans le notebook

Chaque entrée du dictionnaire retourné est un DataFrame, prêt à afficher
dans les sections « Analyse des erreurs » des notebooks 01 et 02.

Par défaut le texte est normalisé (normalize.py) : on analyse les erreurs
de contenu, pas les différences d'écriture.
"""
import re
from pathlib import Path

import jiwer
import pandas as pd
import sacrebleu

from .metrics import bleu, cer, chrf, wer
from .normalize import normalize
from .score import parse_name

# Un mot est « latin » s'il contient au moins une lettre de l'alphabet latin
# (mots français/anglais insérés dans le tunisien : alternance de codes).
LATIN_WORD = re.compile(r"[A-Za-zÀ-ÿ]")

# Tranches de durée (secondes) pour l'analyse par longueur de segment.
DURATION_BINS = [0, 5, 10, 20, 30]


def _segment_score(ref: str, hyp: str, task: str) -> float:
    """Score d'un seul segment : WER pour l'ASR, chrF de phrase pour la
    traduction (le BLEU de phrase est trop instable sur des phrases courtes)."""
    if task == "asr":
        return 100 * jiwer.wer(ref, hyp) if ref.strip() else float("nan")
    return sacrebleu.sentence_chrf(hyp, [ref]).score


def _group_scores(group: pd.DataFrame, task: str) -> pd.Series:
    """Scores corpus d'un sous-ensemble de segments (un talk, une tranche...)."""
    refs, hyps = group["ref"].tolist(), group["hyp"].tolist()
    if task == "asr":
        out = {"WER": wer(refs, hyps), "CER": cer(refs, hyps)}
    else:
        out = {"BLEU": bleu(refs, hyps), "chrF": chrf(refs, hyps)}
    return pd.Series({"segments": len(group), **{k: round(v, 2) for k, v in out.items()}})


def _summary(df: pd.DataFrame) -> pd.DataFrame:
    """Décompte global des erreurs au niveau des mots.
    S = substitution (mot remplacé), D = suppression (mot oublié),
    I = insertion (mot ajouté). WER = (S + D + I) / nombre de mots de référence."""
    keep = df["ref"].str.strip() != ""
    out = jiwer.process_words(df.loc[keep, "ref"].tolist(), df.loc[keep, "hyp"].tolist())
    n_ref = out.hits + out.substitutions + out.deletions
    # Hallucination : hypothèse plus de 3 fois plus longue que la référence
    # (Whisper répète parfois la même phrase en boucle).
    ratio = df["hyp"].str.split().str.len() / df["ref"].str.split().str.len().clip(lower=1)
    rows = [
        ("mots de référence", n_ref, 100.0),
        ("corrects", out.hits, 100 * out.hits / n_ref),
        ("substitutions (S)", out.substitutions, 100 * out.substitutions / n_ref),
        ("suppressions (D)", out.deletions, 100 * out.deletions / n_ref),
        ("insertions (I)", out.insertions, 100 * out.insertions / n_ref),
        ("segments hyp. > 3x réf.", int((ratio > 3).sum()), 100 * (ratio > 3).mean()),
        ("segments hyp. vide", int((df["hyp"].str.strip() == "").sum()),
         100 * (df["hyp"].str.strip() == "").mean()),
    ]
    return pd.DataFrame(rows, columns=["", "nombre", "%"]).round(2).set_index("")


def _confusions(df: pd.DataFrame, top: int) -> dict:
    """Les erreurs les plus fréquentes : quels mots sont confondus, oubliés, ajoutés.
    jiwer regroupe les substitutions qui se suivent : une « paire » peut donc
    contenir plusieurs mots (ex. « that is » -> « i mean »)."""
    keep = df["ref"].str.strip() != ""
    out = jiwer.process_words(df.loc[keep, "ref"].tolist(), df.loc[keep, "hyp"].tolist())
    subs, ins, dels = jiwer.collect_error_counts(out)
    sub_df = pd.DataFrame(
        [(r, h, n) for (r, h), n in subs.items()], columns=["référence", "hypothèse", "nombre"])
    return {
        "confusions": sub_df.sort_values("nombre", ascending=False).head(top).reset_index(drop=True),
        "deleted": pd.DataFrame(sorted(dels.items(), key=lambda x: -x[1])[:top], columns=["mot oublié", "nombre"]),
        "inserted": pd.DataFrame(sorted(ins.items(), key=lambda x: -x[1])[:top], columns=["mot ajouté", "nombre"]),
    }


def _latin(df: pd.DataFrame) -> pd.DataFrame:
    """ASR seulement : effet de l'alternance de codes (mots en alphabet latin).
    On recalcule le WER en gardant (1) tous les mots, (2) seulement les mots
    en alphabet arabe, (3) seulement les mots en alphabet latin, des deux
    côtés. Si (3) est bien pire que (2), le modèle a du mal avec le français
    et l'anglais insérés dans le tunisien."""
    def only(text, latin):
        return " ".join(w for w in text.split() if bool(LATIN_WORD.search(w)) == latin)

    rows = {"tous les mots": (df["ref"], df["hyp"])}
    for name, latin in [("mots arabes seulement", False), ("mots latins seulement", True)]:
        rows[name] = (df["ref"].map(lambda t: only(t, latin)), df["hyp"].map(lambda t: only(t, latin)))

    total = df["ref"].str.split().str.len().sum()
    out = []
    for name, (r, h) in rows.items():
        n = r.str.split().str.len().sum()
        out.append({"mots": name, "mots de référence": n,
                    "% des mots": round(100 * n / total, 1),
                    "WER": round(wer(r.tolist(), h.tolist()), 2) if n else None})
    return pd.DataFrame(out).set_index("mots")


def error_report(csv, task: str = None, normalized: bool = True, top: int = 15,
                 n_examples: int = 5, durations=None, min_words: int = 3) -> dict:
    """Construit le rapport d'erreurs d'un CSV de prédictions.

    csv        : chemin du CSV (segment_id,talk_id,split,reference,hypothesis)
    task       : "asr" ou "st" ; déduit du nom de fichier si absent
    normalized : appliquer normalize() avant l'analyse (recommandé)
    top        : nombre de paires confondues / mots oubliés / ajoutés à garder
    n_examples : nombre de meilleurs et de pires exemples
    durations  : dict segment_id -> durée (s), ou None. Si le CSV a une
                 colonne « duration », elle est utilisée directement.
                 Ex. : dict(zip(ds["segment_id"], ds["duration"])) avec
                 ds = load_split("test", with_audio=False)
    min_words  : les exemples ne sont choisis que parmi les références
                 d'au moins `min_words` mots (les très courtes sont peu parlantes)
    """
    task = task or parse_name(csv)["task"]
    df = pd.read_csv(csv, keep_default_na=False)
    prep = normalize if normalized else (lambda t: t)
    df["ref"] = df["reference"].map(prep)
    df["hyp"] = df["hypothesis"].map(prep)

    report = {"summary": _summary(df)}
    report.update(_confusions(df, top))

    if task == "asr":
        report["latin"] = _latin(df)

    # Score par talk : montre si un orateur ou un thème est bien plus difficile.
    if "talk_id" in df:
        report["by_talk"] = (df.groupby("talk_id")[["ref", "hyp"]]
                             .apply(_group_scores, task=task)
                             .sort_values("WER" if task == "asr" else "BLEU"))

    # Score par durée de segment (si on dispose des durées).
    if "duration" not in df and durations is not None:
        df["duration"] = df["segment_id"].map(durations)
    if "duration" in df and df["duration"].notna().any():
        df["tranche"] = pd.cut(df["duration"].astype(float), DURATION_BINS)
        report["by_duration"] = (df.dropna(subset=["tranche"])
                                 .groupby("tranche", observed=True)[["ref", "hyp"]]
                                 .apply(_group_scores, task=task))

    # Exemples : meilleurs et pires segments selon le score par segment.
    df["score_segment"] = [_segment_score(r, h, task) for r, h in zip(df["ref"], df["hyp"])]
    pool = df[df["ref"].str.split().str.len() >= min_words].dropna(subset=["score_segment"])
    best_first = task != "asr"  # chrF : plus haut = mieux ; WER : plus bas = mieux
    ranked = pool.sort_values("score_segment", ascending=not best_first)
    cols = ["segment_id", "reference", "hypothesis", "score_segment"]
    report["examples"] = pd.concat([
        ranked.head(n_examples)[cols].assign(type="meilleur"),
        ranked.tail(n_examples)[cols].assign(type="pire"),
    ]).round(2).reset_index(drop=True)
    report["segments"] = df  # table complète, pour d'autres graphiques
    return report
