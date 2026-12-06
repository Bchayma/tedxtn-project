"""Statistiques et figures de la section « Données »."""
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from .common import SPLITS
from .load import load_split


def frames() -> dict:
    return {s: load_split(s, with_audio=False).to_pandas() for s in SPLITS}


def words(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def summary(data: dict) -> pd.DataFrame:
    return pd.DataFrame({
        s: {"segments": len(d), "talks": d["talk_id"].nunique(),
            "heures": round(d["duration"].sum() / 3600, 2),
            "durée moyenne (s)": round(d["duration"].mean(), 2),
            "% segments avec alphabet latin":
                round(100 * d["transcription"].str.contains("[A-Za-z]").mean(), 1)}
        for s, d in data.items()}).T


def histograms(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for s, d in data.items():
        axes[0].hist(d["duration"], bins=30, range=(0, 30), histtype="step", density=True, label=s)
        lengths = d["transcription"].map(lambda t: len(words(t)))
        axes[1].hist(lengths, bins=30, range=(0, 90), histtype="step", density=True, label=s)
    axes[0].set(xlabel="durée (s)", ylabel="densité", title="Durée des segments")
    axes[1].set(xlabel="mots", title="Longueur des transcriptions")
    axes[0].legend()
    plt.tight_layout()
    plt.show()


def vocabulary(data: dict, top: int = 20):
    train = Counter(w for t in data["train"]["transcription"] for w in words(t))
    test = {w for t in data["test"]["transcription"] for w in words(t)}
    oov = test - set(train)
    print(f"Mots du test absents du train : {len(oov)} / {len(test)} "
          f"({100 * len(oov) / len(test):.1f} % du vocabulaire test)")
    return pd.DataFrame(train.most_common(top), columns=["mot", "occurrences"])
