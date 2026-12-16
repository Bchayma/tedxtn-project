"""Calcul des scores d'une expérience et écriture dans results/metrics.csv (M5).

Utilisation (depuis un notebook ou un script) :

    from src.eval import score
    score("results/predictions/st_whisper-small_finetuned_test.csv")
    score("results/predictions/asr_whisper-small_zeroshot_test.csv", task="asr")

Entrée : un CSV de prédictions au format commun du groupe
    segment_id,talk_id,split,reference,hypothesis

Sortie : deux lignes ajoutées à results/metrics.csv, une sur le texte brut
et une sur le texte normalisé (voir normalize.py) :
    experience,module,modele,split,normalisation,WER,CER,BLEU,chrF,COMET,date

Si l'expérience a déjà été scorée (même experience, split, normalisation),
l'ancienne ligne est REMPLACÉE : on peut relancer sans créer de doublons.
"""
from datetime import date
from pathlib import Path

import pandas as pd

from .metrics import bleu, cer, chrf, wer
from .normalize import normalize

# Racine du dépôt, trouvée à partir de ce fichier (src/eval/score.py) :
# fonctionne que l'on lance le code depuis la racine ou depuis notebooks/.
ROOT = Path(__file__).resolve().parents[2]
METRICS_CSV = ROOT / "results" / "metrics.csv"

COLUMNS = ["experience", "module", "modele", "split", "normalisation",
           "WER", "CER", "BLEU", "chrF", "COMET", "date"]

# Métriques calculées selon la tâche :
#   asr : la sortie est une transcription en tunisien -> taux d'erreur
#   st  : la sortie est une traduction anglaise (directe ou cascade) -> BLEU/chrF
TASK_METRICS = {
    "asr": {"WER": wer, "CER": cer},
    "st": {"BLEU": bleu, "chrF": chrf},
}


def parse_name(csv_path) -> dict:
    """Déduit les métadonnées du nom de fichier, selon la convention de
    src/asr/predict.py : <tache>_<modele>_<tag>_<split>.csv
    ex. st_whisper-small_finetuned_test.csv
        -> tache=st, modele=whisper-small, tag=finetuned, split=test
    Préfixes : asr (transcription), st (traduction directe), cascade (ASR -> NLLB, M4),
    mt (NLLB sur la transcription de référence, M4).
    """
    stem = Path(csv_path).stem
    experience, _, split = stem.rpartition("_")
    parts = experience.split("_")
    prefix, tag = parts[0], parts[-1]
    modele = "_".join(parts[1:-1]) or parts[-1]
    # Module responsable de l'expérience (sert à regrouper les tableaux) :
    #   asr_*     -> M2 (baselines ET fine-tuning ASR sont dans le module de P2)
    #   st_*      -> M2 pour les baselines zero-shot, M3 pour le fine-tuning direct
    #   cascade_* et mt_* (traduction NLLB) -> M4
    if prefix in ("cascade", "mt"):
        module = "M4"
    elif prefix == "asr":
        module = "M2"
    elif tag == "finetuned":
        module = "M3"
    else:
        module = "M2"
    task = "asr" if prefix == "asr" else "st"
    return {"experience": experience, "split": split, "modele": modele,
            "module": module, "task": task}


def compute(refs, hyps, task: str) -> dict:
    """Calcule les métriques de la tâche sur des listes déjà préparées."""
    return {name: round(fn(refs, hyps), 2) for name, fn in TASK_METRICS[task].items()}


def score(csv, task: str = None, module: str = None, modele: str = None,
          write: bool = True, metrics_csv=METRICS_CSV) -> pd.DataFrame:
    """Score un CSV de prédictions, en brut et en normalisé.

    csv    : chemin du CSV de prédictions
    task   : "asr" ou "st" ; par défaut déduit du nom de fichier (préfixe)
    module, modele : pour forcer les valeurs déduites du nom de fichier
    write  : si True, met à jour results/metrics.csv
    Retourne un DataFrame avec les lignes calculées (pratique dans un notebook).
    """
    meta = parse_name(csv)
    task = task or meta["task"]
    if task not in TASK_METRICS:
        raise ValueError(f"task inconnue : {task!r} (attendu : {list(TASK_METRICS)})")

    # keep_default_na=False : une hypothèse vide reste "" au lieu de NaN.
    df = pd.read_csv(csv, keep_default_na=False)
    missing = {"segment_id", "reference", "hypothesis"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv} : colonnes manquantes {missing}")

    refs, hyps = df["reference"].tolist(), df["hypothesis"].tolist()
    n_empty = sum(1 for r in refs if not str(r).strip())
    if n_empty and task == "asr":
        print(f"{Path(csv).name} : {n_empty} référence(s) vide(s) ignorée(s) pour WER/CER")

    rows = []
    for label, prep in [("brut", lambda t: t), ("normalisé", normalize)]:
        values = compute([prep(r) for r in refs], [prep(h) for h in hyps], task)
        rows.append({
            "experience": meta["experience"],
            "module": module or meta["module"],
            "modele": modele or meta["modele"],
            # On prend le split écrit dans le CSV s'il existe (plus sûr que le nom).
            "split": df["split"].iloc[0] if "split" in df else meta["split"],
            "normalisation": label,
            **values,
            "COMET": None,  # optionnel (unbabel-comet), rempli plus tard si calculé
            "date": date.today().isoformat(),
        })
    result = pd.DataFrame(rows).reindex(columns=COLUMNS)

    if write:
        _append(result, Path(metrics_csv))
    return result


def _append(new: pd.DataFrame, path: Path) -> None:
    """Ajoute les lignes à metrics.csv en remplaçant celles de la même expérience."""
    key = ["experience", "split", "normalisation"]
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        # On retire les anciennes lignes qui ont la même clé que les nouvelles.
        merged = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[merged["_merge"].values == "left_only"]
        table = pd.concat([old, new], ignore_index=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        table = new
    table.reindex(columns=COLUMNS).to_csv(path, index=False, encoding="utf-8")
