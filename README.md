# tedxtn-project

ASR et traduction de la parole tunisienne sur TEDxTN (projet commun GenAI / NLP).

## Branches et modules
`main` est protégée (fusion par pull request uniquement) ; on intègre dans `develop`, puis `develop` → `main` par PR.

| Branche | Module | Sections des notebooks |
|---|---|---|
| `module/m1-data` | M1 Données | Introduction, Données et prétraitement, Références (01 et 02) |
| `module/m2-baseline` | M2 Baselines | Méthodologie (01), Baseline (01 et 02) |
| `module/m3-finetune` | M3 Adaptation | Adaptation du modèle (01 et 02) |
| `module/m4-translation` | M4 Traduction | Méthodologie (02), Approche directe vs pipeline (02) |
| `module/m5-eval` | M5 Évaluation | Résultats, Analyse des erreurs, Limites, Conclusion (01 et 02) |

## Stockage partagé
- Organisation Hugging Face du groupe : datasets **privés** uniquement (licence), modèles adaptés.
- Drive partagé `TEDxTN/` : `cache/` (données préparées, `TEDXTN_DATA`) et `checkpoints/`.

## Organisation
- `src/data/` : préparation, `load_split`, exploration (M1)
- `src/asr/` : `predict` / `transcribe` (baseline Whisper, M2) et `train` (fine-tuning, M2/M3)
- `scripts/` : `prepare_data.py`, `smoke_test.py`, `run_baseline.py`, `train_asr.py`
- `notebooks/` : `01_Tunisian_ASR.ipynb`, `02_Speech_to_Text_Translation.ipynb`
- `notebooks/sections/` : sections rédigées par module avant assemblage

## Installation
    pip install -r requirements.txt      # + ffmpeg et deno sur le système

## Données
L'audio n'est pas distribué avec TEDxTN : il est téléchargé depuis les URL du dépôt.

**Données déjà préparées.** Elles ne sont pas dans le dépôt (`/data/` est ignoré). Pour les utiliser, demander un accès
au Drive `TEDxTN/cache` ou au dataset privé du groupe sur Hugging Face, puis pointer `TEDXTN_DATA` vers ce dossier.
Sans cet accès, il faut relancer `prepare_data.py`, ce qui retélécharge environ 25 h de vidéos.

    export TEDXTN_DATA=data              # ou un dossier Drive : .../TEDxTN/cache
    python scripts/smoke_test.py --fake  # vérifie le code, sans réseau
    python scripts/prepare_data.py --max-talks 1   # essai réel
    python scripts/prepare_data.py       # corpus complet (reprend les WAV déjà présents)
    python scripts/smoke_test.py

Les vidéos indisponibles et les segments écartés sont listés dans `manifests/report.json`.
YouTube bloque les machines Colab (« Sign in to confirm you're not a bot »), même avec des cookies :
la préparation se fait en local, puis l'archive est déposée sur le Drive.

**Utiliser les données du Drive (Colab).** Dans Drive, « Partagés avec moi » → clic droit sur `TEDxTN` →
Organiser → Ajouter un raccourci → Mon Drive. Puis, au début du notebook :

    from google.colab import drive; drive.mount('/content/drive')
    import os
    !mkdir -p /content/data && tar -xf /content/drive/MyDrive/TEDxTN/cache/tedxtn_cache.tar -C /content/data
    os.environ["TEDXTN_DATA"] = "/content/data"

## Interface
    from src.data import load_split
    ds = load_split("train")   # "train" | "validation" (ou "dev") | "test"
    # segment_id, talk_id, audio (16 kHz), transcription, translation, duration
    ds = load_split("test", with_audio=False)

### Signatures des autres modules
*Proposition à valider en réunion de lancement — remplacer par la version validée.*

    # M2 / M3 — ASR (src/asr, fusionné)
    predict(model_id, split, task="transcribe", experience=None, limit=None, batch_size=8) -> Path
        # écrit results/predictions/<experience>_<split>.csv : segment_id,talk_id,split,reference,hypothesis
    transcribe(model, processor, ds, task="transcribe", batch_size=8) -> list[str]
    train(task="transcribe", config=None)    # task="translate" pour la traduction directe
    # M4 — traduction
    translate_text(model, texts: list[str]) -> list[str]
    translate_speech(model, ds) -> list[str]
    # M5 — évaluation
    wer(refs: list[str], hyps: list[str]) -> float
    cer(refs: list[str], hyps: list[str]) -> float
    bleu(refs: list[str], hyps: list[str]) -> float
    chrf(refs: list[str], hyps: list[str]) -> float

Validé le : — · Présents : —

## Ordre d'exécution
Préparation des données, puis notebook 01, puis notebook 02.

## Licence des données
CC BY-NC-ND 4.0 : ne jamais publier l'audio ni les segments (dataset Hugging Face privé uniquement).

## Modèles
ST (M3) : https://huggingface.co/tedxtn-groupe-igl5/tedxtn-st-whisper-small (privé, accès via l'organisation tedxtn-groupe-igl5).
Liens à ajouter.
