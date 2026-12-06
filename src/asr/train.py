"""Fine-tuning de Whisper, commun à l'ASR (M2) et à la traduction directe (M3).

    train("transcribe", config)   # labels = transcription tunisienne
    train("translate", config)    # labels = traduction anglaise

Seule la colonne des labels et la métrique changent entre les deux tâches.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import jiwer
import sacrebleu
import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from src.data import load_split
from src.data.common import SAMPLING_RATE

from .predict import LANGUAGE, MAX_NEW_TOKENS, TASKS

MAX_LABEL_TOKENS = 448  # longueur maximale du décodeur de Whisper

# Valeurs du plan de travail. Chaque clé peut être remplacée dans `config`.
DEFAULT_CONFIG = {
    "base_model": "openai/whisper-small",
    "learning_rate": 1e-5,
    "warmup_steps": 500,
    "batch_size": 16,
    "gradient_accumulation_steps": 1,  # 8 x 2 si la mémoire GPU manque
    "max_steps": 4000,                 # ~4 époques sur 15 626 segments
    "eval_steps": 500,
    "logging_steps": 25,
    "seed": 42,
    "train_limit": None,               # nb de segments pour un essai rapide
    "eval_limit": None,
    "hub_model_id": None,              # ex. "<org>/tedxtn-asr-whisper-small" ; None = pas d'envoi
    "hub_private": True,               # données sous licence NC-ND : dépôt privé par défaut
    "output_dir": None,                # défaut : checkpoints/<nom de l'expérience>
    "resume": False,                   # reprendre depuis le dernier checkpoint (local ou Hub)
    "log_dir": "results/training",     # historique et configuration (fichiers versionnés)
}


def _subset(ds, n):
    # Même tirage aléatoire (graine 42) que predict(), pour couvrir plusieurs talks.
    return ds.shuffle(seed=42).select(range(min(n, len(ds)))) if n else ds


def _make_transform(processor, column):
    """Transformation appliquée à la volée par le DataLoader.

    Pré-calculer les spectrogrammes de 15 626 segments prendrait ~15 Go
    (80 x 3000 flottants chacun) : on les calcule au moment du batch.
    """
    def transform(batch):
        arrays = [a["array"] for a in batch["audio"]]
        feats = processor.feature_extractor(arrays, sampling_rate=SAMPLING_RATE).input_features
        # Les jetons spéciaux <|ar|><|transcribe|> (ou <|translate|>) sont ajoutés
        # en tête par le tokenizer grâce à set_prefix_tokens.
        labels = processor.tokenizer(batch[column], truncation=True,
                                     max_length=MAX_LABEL_TOKENS).input_ids
        return {"input_features": feats, "labels": labels}
    return transform


@dataclass
class DataCollator:
    """Regroupe les exemples en batch.

    Le padding des labels est remplacé par -100 : la loss l'ignore.
    Le premier jeton <|startoftranscript|> est retiré car le modèle
    l'ajoute lui-même en entrée du décodeur.
    """
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch


def _make_metrics(processor, task):
    """WER/CER (ASR) ou BLEU/chrF (traduction), calculés comme M5 (jiwer, sacrebleu)
    sur les textes bruts : la normalisation n'intervient qu'à l'évaluation finale."""
    tok = processor.tokenizer

    def compute(pred):
        pred_ids, label_ids = pred.predictions, pred.label_ids
        pred_ids[pred_ids == -100] = tok.pad_token_id
        label_ids[label_ids == -100] = tok.pad_token_id
        hyps = [h.strip() for h in tok.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [r.strip() for r in tok.batch_decode(label_ids, skip_special_tokens=True)]
        if task == "transcribe":
            return {"wer": 100 * jiwer.wer(refs, hyps), "cer": 100 * jiwer.cer(refs, hyps)}
        return {"bleu": sacrebleu.corpus_bleu(hyps, [refs]).score,
                "chrf": sacrebleu.corpus_chrf(hyps, [refs]).score}
    return compute


def _resume_checkpoint(cfg, out_dir: Path):
    """Dernier checkpoint local ; sinon celui envoyé sur le Hub (session Kaggle coupée)."""
    if not cfg["resume"]:
        return None
    local = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if local:
        return str(local[-1])
    if cfg["hub_model_id"]:
        from huggingface_hub import snapshot_download
        snapshot_download(cfg["hub_model_id"], allow_patterns=["last-checkpoint/*"],
                          local_dir=out_dir)
        if (out_dir / "last-checkpoint").exists():
            return str(out_dir / "last-checkpoint")
    print("Aucun checkpoint trouvé : entraînement depuis le début.")
    return None


def train(task: str = "transcribe", config: dict = None):
    """Fine-tune Whisper et renvoie le Seq2SeqTrainer (historique dans trainer.state)."""
    if task not in TASKS:
        raise ValueError(f"task inconnue : {task!r} (attendu : {list(TASKS)})")
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    prefix = "asr" if task == "transcribe" else "st"
    experience = f"{prefix}_{cfg['base_model'].split('/')[-1]}_finetuned"
    out_dir = Path(cfg["output_dir"] or f"checkpoints/{experience}")
    on_cuda = torch.cuda.is_available()

    # Modèle et processeur : la langue de l'audio reste "arabic" dans les deux tâches.
    processor = WhisperProcessor.from_pretrained(cfg["base_model"])
    processor.tokenizer.set_prefix_tokens(language=LANGUAGE, task=task)
    model = WhisperForConditionalGeneration.from_pretrained(cfg["base_model"])
    model.generation_config.language = LANGUAGE
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False  # incompatible avec le gradient checkpointing

    # Données : labels = transcription ou traduction selon la tâche.
    transform = _make_transform(processor, TASKS[task])
    train_ds = _subset(load_split("train"), cfg["train_limit"]).with_transform(transform)
    eval_ds = _subset(load_split("validation"), cfg["eval_limit"]).with_transform(transform)

    metric = "wer" if task == "transcribe" else "bleu"
    hub = cfg["hub_model_id"]
    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=max(1, cfg["batch_size"] // 2),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_steps=cfg["warmup_steps"],
        max_steps=cfg["max_steps"],
        gradient_checkpointing=True,  # recalcule les activations : moins de mémoire, ~20 % plus lent
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=on_cuda,
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_steps=cfg["eval_steps"],
        logging_steps=cfg["logging_steps"],
        predict_with_generate=True,
        generation_max_length=MAX_NEW_TOKENS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=metric,
        greater_is_better=(metric == "bleu"),
        remove_unused_columns=False,  # sinon le Trainer supprime la colonne audio avant la transformation
        dataloader_num_workers=2,
        report_to="none",
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        push_to_hub=bool(hub),
        hub_model_id=hub,
        hub_private_repo=cfg["hub_private"],
        hub_strategy="checkpoint" if hub else "every_save",  # garde last-checkpoint/ sur le Hub
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=eval_ds,
        data_collator=DataCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=_make_metrics(processor, task),
        processing_class=processor,  # sauvegardé avec chaque checkpoint, nécessaire à predict()
    )
    trainer.train(resume_from_checkpoint=_resume_checkpoint(cfg, out_dir))

    # Meilleur modèle (selon la validation) : sauvegarde locale et envoi sur le Hub.
    trainer.save_model(str(out_dir / "best"))
    processor.save_pretrained(str(out_dir / "best"))
    if hub:
        trainer.push_to_hub(commit_message=f"Meilleur modèle ({metric} de validation)")

    # Historique (courbes d'apprentissage) et configuration : petits fichiers versionnés.
    log_dir = Path(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{experience}_log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    (log_dir / f"{experience}_config.json").write_text(
        json.dumps({"task": task, **cfg, "best_checkpoint": trainer.state.best_model_checkpoint,
                    f"best_{metric}": trainer.state.best_metric}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(f"Meilleur {metric} de validation : {trainer.state.best_metric}")
    return trainer
