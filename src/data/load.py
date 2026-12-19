import json

from datasets import Audio, Dataset

from .common import SAMPLING_RATE, SPLITS, data_root


def load_split(split: str, with_audio: bool = True) -> Dataset:
    """Renvoie un Dataset : segment_id, talk_id, audio (16 kHz),
    transcription, translation, duration.

    split : "train", "validation" (ou "dev"), "test".
    """
    split = "validation" if split == "dev" else split
    if split not in SPLITS:
        raise ValueError(f"split inconnu : {split!r} (attendu : {list(SPLITS)})")
    path = data_root() / "manifests" / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : lancer scripts/prepare_data.py")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        raise ValueError(f"{path} est vide : voir manifests/report.json")
    ds = Dataset.from_list(rows)
    if not with_audio:
        return ds.remove_columns("audio")
    root = data_root().resolve()
    # Les manifestes écrits sous Windows contiennent des "\\" : illisibles sur Colab sans conversion.
    ds = ds.map(lambda r: {"audio": str(root / r["audio"].replace("\\", "/"))},
                load_from_cache_file=False)
    return ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE))  # décodage à la volée
