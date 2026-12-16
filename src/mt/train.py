"""Fine-tuning de NLLB-200 sur TEDxTN (transcription tunisienne -> traduction anglaise).

Même esprit que src/asr/train.py : graine 42, meilleur checkpoint choisi sur la
validation (BLEU), configuration et historique écrits dans results/training/.

Peut se lancer dans un processus séparé (GPU propre, conseillé sur Kaggle) :
  python -m src.mt.train --train-file train.jsonl --val-file val.jsonl --push
"""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # avant import torch

import numpy as np
import pandas as pd
import sacrebleu
import torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

from .translate import DEFAULT_MODEL, FINETUNED_MODEL, SRC_LANG, TGT_LANG

DEFAULT_CONFIG = {
    "experiment": "mt_nllb-600m",
    "base_model": DEFAULT_MODEL,
    "hub_model_id": FINETUNED_MODEL,
    "push_to_hub": False,
    "output_dir": "checkpoints/mt_nllb-600m",
    "training_dir": "results/training",
    "learning_rate": 5e-5,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,   # batch effectif 4 x 4 = 16
    "gradient_accumulation_steps": 4,
    "per_device_eval_batch_size": 8,
    "gradient_checkpointing": True,     # moins de mémoire GPU (un peu plus lent)
    "freeze_embeddings": False,         # True : embeddings partagés gelés (~2 Go de moins)
    "warmup_steps": 150,
    "weight_decay": 0.01,
    "optim": "adafactor",          # économise la mémoire GPU
    "fp16": False,                 # NLLB peut donner une loss NaN en fp16
    "max_length": 128,
    "seed": 42,
}


def _prepare(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    d = df[(df["transcription"].astype(str).str.strip() != "") &
           (df["translation"].astype(str).str.strip() != "")]
    ds = Dataset.from_pandas(d[["transcription", "translation"]].astype(str).reset_index(drop=True))
    return ds.map(lambda b: tokenizer(b["transcription"], text_target=b["translation"],
                                      max_length=max_length, truncation=True),
                  batched=True, remove_columns=["transcription", "translation"])


def train(train_df: pd.DataFrame, val_df: pd.DataFrame, config: dict | None = None,
          token: str | None = None):
    """Fine-tune NLLB. Renvoie (trainer, dossier du meilleur modèle).
    train_df / val_df : colonnes transcription et translation (ex. load_split(...).to_pandas())."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    tgt_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    train_ds = _prepare(train_df, tokenizer, cfg["max_length"])
    val_ds = _prepare(val_df, tokenizer, cfg["max_length"])

    def compute_metrics(p):
        preds, labels = p
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        hyp = [h.strip() for h in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        ref = [r.strip() for r in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {"bleu": sacrebleu.corpus_bleu(hyp, [ref]).score,
                "chrf": sacrebleu.corpus_chrf(hyp, [ref]).score}

    def build_trainer(bs, accum, eval_bs, freeze):
        model = AutoModelForSeq2SeqLM.from_pretrained(cfg["base_model"]).float()
        if freeze:   # embeddings partagés avec lm_head : 256k x 1024, ~1 Go de gradients en moins
            model.get_input_embeddings().weight.requires_grad_(False)
        model.generation_config.forced_bos_token_id = tgt_id
        model.generation_config.max_length = cfg["max_length"]
        if cfg["gradient_checkpointing"]:
            model.config.use_cache = False
        args = Seq2SeqTrainingArguments(
            output_dir=cfg["output_dir"],
            learning_rate=cfg["learning_rate"], num_train_epochs=cfg["num_train_epochs"],
            per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
            per_device_eval_batch_size=eval_bs, eval_accumulation_steps=16,
            gradient_checkpointing=cfg["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False} if cfg["gradient_checkpointing"] else None,
            warmup_steps=cfg["warmup_steps"], weight_decay=cfg["weight_decay"],
            optim=cfg["optim"], fp16=cfg["fp16"],
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            load_best_model_at_end=True, metric_for_best_model="bleu", greater_is_better=True,
            predict_with_generate=True, generation_max_length=cfg["max_length"],
            logging_steps=100, seed=cfg["seed"], report_to="none", disable_tqdm=True,
        )
        return Seq2SeqTrainer(
            model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
            processing_class=tokenizer, compute_metrics=compute_metrics,
        )

    # Repli automatique en cas de manque de mémoire GPU : batch divisé par 2 (accumulation
    # doublée, batch effectif inchangé), puis embeddings gelés.
    bs, accum = cfg["per_device_train_batch_size"], cfg["gradient_accumulation_steps"]
    eval_bs, freeze = cfg["per_device_eval_batch_size"], cfg["freeze_embeddings"]
    attempts = [(bs, accum, eval_bs, freeze)]
    if bs > 1:
        attempts.append((max(1, bs // 2), accum * 2, max(1, eval_bs // 2), freeze))
    attempts += [(max(1, bs // 2), accum * 2, max(1, eval_bs // 2), True),
                 (1, bs * accum, 1, True)]
    for k, (bs, accum, eval_bs, freeze) in enumerate(attempts):
        trainer = build_trainer(bs, accum, eval_bs, freeze)
        oom = False
        try:
            print(f"Entraînement : batch {bs} x accumulation {accum}, batch d'évaluation {eval_bs}, "
                  f"embeddings gelés = {freeze}", flush=True)
            trainer.train()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower() or k == len(attempts) - 1:
                raise
            oom = True
            print("Mémoire GPU insuffisante : nouvel essai avec des réglages plus légers.", flush=True)
        if not oom:
            break
        # nettoyage hors du bloc except, sinon la trace de l'erreur garde la mémoire occupée
        try:
            trainer.accelerator.free_memory()
        except Exception:
            pass
        trainer.model.cpu()
        trainer = None
        gc.collect()
        torch.cuda.empty_cache()
    cfg.update(per_device_train_batch_size=bs, gradient_accumulation_steps=accum,
               per_device_eval_batch_size=eval_bs, freeze_embeddings=freeze)

    best_dir = Path(cfg["output_dir"]) / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    tdir = Path(cfg["training_dir"])
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / f"{cfg['experiment']}_config.json", "w", encoding="utf-8") as f:
        json.dump({**cfg, "best_checkpoint": trainer.state.best_model_checkpoint,
                   "best_val_bleu": trainer.state.best_metric}, f, indent=2, ensure_ascii=False)
    pd.DataFrame(trainer.state.log_history).to_csv(tdir / f"{cfg['experiment']}_history.csv", index=False)

    if cfg["push_to_hub"]:
        trainer.model.push_to_hub(cfg["hub_model_id"], private=True, token=token)
        tokenizer.push_to_hub(cfg["hub_model_id"], private=True, token=token)
    return trainer, best_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tuning de NLLB (M4)")
    p.add_argument("--train-file", required=True, help="jsonl/csv avec transcription, translation")
    p.add_argument("--val-file", required=True)
    p.add_argument("--output-dir", default=DEFAULT_CONFIG["output_dir"])
    p.add_argument("--training-dir", default=DEFAULT_CONFIG["training_dir"])
    p.add_argument("--push", action="store_true", help="publier sur le Hub (HF_TOKEN dans l'environnement)")
    p.add_argument("--freeze-embeddings", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    def _read(f):
        return pd.read_json(f, lines=True) if str(f).endswith(".jsonl") else pd.read_csv(f)

    _, best = train(_read(a.train_file), _read(a.val_file),
                    {"output_dir": a.output_dir, "training_dir": a.training_dir, "push_to_hub": a.push,
                     "freeze_embeddings": a.freeze_embeddings, "seed": a.seed},
                    token=os.environ.get("HF_TOKEN"))
    print(f"BEST_DIR={best}", flush=True)
