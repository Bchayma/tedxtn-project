"""Baseline Whisper zero-shot.

Usage :
    python scripts/run_baseline.py --split validation --limit 200     # essai rapide
    python scripts/run_baseline.py --model openai/whisper-small --split test
    python scripts/run_baseline.py --model openai/whisper-large-v3 --split test
    python scripts/run_baseline.py --task translate --split test      # baseline ST (M3)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.asr import predict

p = argparse.ArgumentParser()
p.add_argument("--model", default="openai/whisper-small")
p.add_argument("--split", default="validation", choices=["train", "validation", "test"])
p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
p.add_argument("--limit", type=int, help="nombre de segments (essai rapide)")
p.add_argument("--batch-size", type=int, default=8)
a = p.parse_args()
predict(a.model, a.split, task=a.task, limit=a.limit, batch_size=a.batch_size)
