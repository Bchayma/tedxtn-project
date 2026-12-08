# M3 : configuration de l'entraînement ST

Commande à lancer sur Kaggle (GPU, un seul : CUDA_VISIBLE_DEVICES=0) :

```
Remplace <TON_USER_OU_ORG> par ton nom d'utilisateur Hugging Face (ou celui de l'organisation du groupe quand Chayma t'y aura invitée).


python scripts/train_asr.py --task translate --hub-model-id <TON_USER_OU_ORG>/tedxtn-st-whisper-small
```

Réglages par défaut (src/asr/train.py) : lr 1e-5, warmup 500, batch 16, 4000 pas,
évaluation tous les 500 pas, graine 42. Métrique de sélection : BLEU de validation.

Si la mémoire GPU manque : ajouter `--batch-size 8 --gradient-accumulation-steps 2`.
Reprise après coupure de session : ajouter `--resume`.