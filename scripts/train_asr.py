"""Fine-tuning de Whisper (ASR ou traduction directe).

Essai rapide (vérifie que la loss baisse et que l'évaluation tourne) :
    python scripts/train_asr.py --train-limit 200 --eval-limit 50 --max-steps 50 --eval-steps 25 --warmup-steps 5

Entraînement complet (Kaggle), avec checkpoints sur le Hub :
    python scripts/train_asr.py --hub-model-id <org>/tedxtn-asr-whisper-small
Reprise après coupure de session :
    python scripts/train_asr.py --hub-model-id <org>/tedxtn-asr-whisper-small --resume
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.asr import train

p = argparse.ArgumentParser()
p.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
p.add_argument("--base-model")
p.add_argument("--max-steps", type=int)
p.add_argument("--eval-steps", type=int)
p.add_argument("--warmup-steps", type=int)
p.add_argument("--batch-size", type=int)
p.add_argument("--gradient-accumulation-steps", type=int)
p.add_argument("--learning-rate", type=float)
p.add_argument("--train-limit", type=int)
p.add_argument("--eval-limit", type=int)
p.add_argument("--hub-model-id")
p.add_argument("--output-dir")
p.add_argument("--resume", action="store_true")
a = vars(p.parse_args())
task = a.pop("task")
# Seules les options données remplacent les valeurs par défaut (DEFAULT_CONFIG).
train(task, {k: v for k, v in a.items() if v not in (None, False)})
