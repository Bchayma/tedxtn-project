# tedxtn-project

ASR et traduction de la parole tunisienne sur TEDxTN (projet commun GenAI / NLP).

## Organisation
- `src/data/` : préparation, `load_split`, exploration (M1)
- `scripts/` : `prepare_data.py`, `smoke_test.py`
- `notebooks/` : `01_Tunisian_ASR.ipynb`, `02_Speech_to_Text_Translation.ipynb`

## Installation
    pip install -r requirements.txt      # + ffmpeg sur le système

## Données
L'audio n'est pas distribué avec TEDxTN : il est téléchargé depuis les URL du dépôt.

    export TEDXTN_DATA=data              # ou un dossier Drive : .../TEDxTN/cache
    python scripts/smoke_test.py --fake  # vérifie le code, sans réseau
    python scripts/prepare_data.py --max-talks 1   # essai réel
    python scripts/prepare_data.py       # corpus complet (reprend les WAV déjà présents)
    python scripts/smoke_test.py

Les vidéos indisponibles et les segments écartés sont listés dans `manifests/report.json`.
Si YouTube bloque Colab, préparer en local puis copier sur le Drive.

## Interface
    from src.data import load_split
    ds = load_split("train")   # "train" | "validation" (ou "dev") | "test"
    # segment_id, talk_id, audio (16 kHz), transcription, translation, duration
    ds = load_split("test", with_audio=False)

Signatures des autres modules : à valider en réunion de lancement.

## Ordre d'exécution
Préparation des données, puis notebook 01, puis notebook 02.

## Licence des données
CC BY-NC-ND 4.0 : ne jamais publier l'audio ni les segments (dataset Hugging Face privé uniquement).

## Modèles
Liens à ajouter.
