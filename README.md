# tedxtn-project

ASR et traduction de la parole tunisienne sur TEDxTN (projet commun GenAI / NLP).
## Membres du groupe
- Chayma Bettaher : M1, données et prétraitement
- Hiba Chaari : M2, baselines et adaptation ASR
- Meriem Mejri : M3, traduction directe de la parole
- Salima Khabou : M4, traduction en cascade
- Chayma Sebri : M5, évaluation et analyse des erreurs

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
- `src/mt/` : traduction en cascade tunisien → anglais avec NLLB-200 (M4) : `load_model`, `translate_text`,
  `save_predictions`, `mt_scores` (BLEU/chrF bruts et normalisés) et `train` (fine-tuning)
- `scripts/` : `prepare_data.py`, `smoke_test.py`, `run_baseline.py`, `train_asr.py`, `run_mt.py`
- `src/eval/` : normalisation, WER, CER, BLEU, chrF et analyse des erreurs (M5)
- `notebooks/` : `01_Tunisian_ASR.ipynb`, `02_Speech_to_Text_Translation.ipynb` et, pour l'extension, `03_Text_Normalization.ipynb`
- `notebooks/sections/` : sections rédigées par module avant assemblage (versions de travail ; les notebooks ci-dessus font foi)
- `results/predictions/` : sorties des modèles, `<tâche>_<modèle>_<variante>_<split>.csv` (tâche : `asr`, `st`, `mt` ou `cascade`)
- `results/training/` : configuration et historique des entraînements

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

## Exécuter les notebooks sur Colab
La première cellule des notebooks clone le dépôt, installe les dépendances et copie les données du Drive. Avant de la lancer :

1. Drive : « Partagés avec moi » → clic droit sur `TEDxTN` → Organiser → Ajouter un raccourci → Mon Drive.
2. GitHub : créer un jeton en lecture seule pour ce dépôt, puis l'ajouter dans les secrets Colab (icône de clé) sous le nom
   `GITHUB_TOKEN`, avec l'accès au notebook activé. Ne jamais écrire le jeton dans une cellule.

En local, définir `TEDXTN_DATA` avant d'ouvrir le notebook (par défaut : `data/` à la racine du dépôt).

## Interface
    from src.data import load_split
    ds = load_split("train")   # "train" | "validation" (ou "dev") | "test"
    # segment_id, talk_id, audio (16 kHz), transcription, translation, duration
    ds = load_split("test", with_audio=False)

### Signatures des autres modules

    # M2 / M3 — ASR (src/asr, fusionné)
    predict(model_id, split, task="transcribe", experience=None, limit=None, batch_size=8) -> Path
        # écrit results/predictions/<experience>_<split>.csv : segment_id,talk_id,split,reference,hypothesis
    transcribe(model, processor, ds, task="transcribe", batch_size=8) -> list[str]
    train(task="transcribe", config=None)    # task="translate" pour la traduction directe
    # M4 — traduction en cascade (src/mt)
    load_model(model_id="facebook/nllb-200-distilled-600M", token=None) -> (model, tokenizer)
    translate_text(model, tokenizer, texts: list[str], batch_size=32, num_beams=4) -> list[str]
        # aeb_Arab -> eng_Latn ; le tokenizer est nécessaire pour NLLB
    save_predictions(df, hypotheses, experiment, split, sources=None) -> Path
        # format commun + colonne source (texte tunisien donné à NLLB)
    train(train_df, val_df, config=None)     # fine-tuning NLLB : from src.mt.train import train
    # M5 — évaluation
    wer(refs: list[str], hyps: list[str]) -> float
    cer(refs: list[str], hyps: list[str]) -> float
    bleu(refs: list[str], hyps: list[str]) -> float
    chrf(refs: list[str], hyps: list[str]) -> float

## Ordre d'exécution
1. Données : `scripts/prepare_data.py`, ou l'archive du Drive.
2. `scripts/smoke_test.py` : vérifie la chaîne sur 20 segments (télécharge whisper-tiny, environ 150 Mo).
3. Entraînements, facultatif (GPU, environ 3 h par modèle) : `scripts/train_asr.py --task transcribe|translate`.
4. Baselines, facultatif (GPU) : `scripts/run_baseline.py --model <modèle> --task transcribe|translate --split test`.
5. `notebooks/01_Tunisian_ASR.ipynb`, puis `02_Speech_to_Text_Translation.ipynb`, puis `03_Text_Normalization.ipynb`.

Les étapes 3 et 4 ne sont pas nécessaires quand leurs résultats sont déjà dans `results/`. Les notebooks ne relancent aucun
entraînement tant que `RUN_TRAINING = False`.

Traduction en cascade (M4), facultatif quand les CSV sont déjà dans `results/predictions/` (GPU conseillé) :

    python scripts/run_mt.py --config zeroshot     # C1 : NLLB zero-shot sur les transcriptions de référence
    python scripts/run_mt.py --config finetuned    # C2 : NLLB fine-tuné (ajouter --train --push pour réentraîner)
    python scripts/run_mt.py --config cascade --asr-csv results/predictions/asr_whisper-small_finetuned_test.csv  # C3

Le fine-tuning a été fait sur Kaggle avec `notebooks/sections/m4_cascade.ipynb` (même code). L'analyse de la
propagation des erreurs est dans `results/analysis/`.

## Licence des données
CC BY-NC-ND 4.0 : ne jamais publier l'audio ni les segments (dataset Hugging Face privé uniquement).

## Modèles
| Tâche | Modèle | Test (841 segments, texte brut) |
|---|---|---|
| ASR (M2) | [tedxtn-asr-whisper-small](https://huggingface.co/tedxtn-groupe-igl5/tedxtn-asr-whisper-small) | WER 37,25 % · CER 18,54 % |
| Traduction directe (M3) | [tedxtn-st-whisper-small](https://huggingface.co/tedxtn-groupe-igl5/tedxtn-st-whisper-small) | BLEU 19,20 · chrF 45,10 |
| Traduction de texte, 2e étape de la cascade (M4) | [tedxtn-mt-nllb-600m](https://huggingface.co/tedxtn-groupe-igl5/tedxtn-mt-nllb-600m) | BLEU 22,38 · chrF 47,60 (cascade complète, avec l'ASR de M2) |

Les modèles sont privés : l'accès se demande à l'organisation `tedxtn-groupe-igl5`. Tous les scores, bruts et normalisés,
sont dans `results/metrics.csv`.
