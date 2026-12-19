"""Télécharge les CSV et l'audio, découpe les segments, écrit un manifeste par split."""
import json
import subprocess
from pathlib import Path

import pandas as pd
import soundfile as sf

from .common import MAX_DURATION, MIN_DURATION, REPO_ID, SAMPLING_RATE, SPLITS, data_root

KEY = ["audio_filename", "start_ms", "end_ms"]


def fetch_metadata(raw: Path) -> None:
    from huggingface_hub import hf_hub_download

    names = [f"{p}{s}.csv" for p in SPLITS.values() for s in ("", ".en")]
    for name in names + ["TEDxTN_URLS.txt"]:
        hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=raw)


def read_urls(path: Path) -> dict:
    urls = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            url, name = line.split(maxsplit=1)  # espace ou tabulation
            urls[name.strip()] = url
    return urls


def download_talk(talk_id: str, url: str, audio_dir: Path, cookies: str = None) -> Path:
    """Audio du talk en WAV mono 16 kHz (ignoré s'il existe déjà)."""
    wav = audio_dir / f"{talk_id}.wav"
    if wav.exists():
        return wav
    cmd = ["yt-dlp", "-f", "bestaudio/best", "-x", "--audio-format", "wav",
           "--postprocessor-args", f"ffmpeg:-ac 1 -ar {SAMPLING_RATE}",
           "-o", str(audio_dir / f"{talk_id}.%(ext)s")]
    if cookies:
        cmd += ["--cookies", cookies]
    subprocess.run(cmd + ["--", url], check=True)
    return wav


def read_pairs(raw: Path, prefix: str):
    """Joint transcription et traduction sur (fichier, début, fin).

    Jamais par position : les deux CSV ne suivent pas forcément le même ordre.
    """
    frames = []
    for suffix, column in (("", "transcription"), (".en", "translation")):
        df = pd.read_csv(raw / f"{prefix}{suffix}.csv")
        df["start_ms"] = (df["start_time"] * 1000).round().astype(int)
        df["end_ms"] = (df["end_time"] * 1000).round().astype(int)
        df[column] = df[column].fillna("").astype(str).str.strip()
        frames.append(df[KEY + [column]])
    n_dup = sum(int(f.duplicated(KEY).sum()) for f in frames)
    src, tgt = (f.drop_duplicates(KEY) for f in frames)
    merged = src.merge(tgt, on=KEY, how="outer", indicator=True)
    unmatched = int((merged["_merge"] != "both").sum())
    pairs = merged[merged["_merge"] == "both"].drop(columns="_merge")
    return pairs.reset_index(drop=True), {"doublons": n_dup, "sans_paire": unmatched}


def filter_pairs(pairs: pd.DataFrame):
    pairs = pairs.assign(duration=(pairs["end_ms"] - pairs["start_ms"]) / 1000)
    empty = (pairs["transcription"] == "") | (pairs["translation"] == "")
    short = ~empty & (pairs["duration"] < MIN_DURATION)
    long = ~empty & (pairs["duration"] > MAX_DURATION)
    counts = {"texte_vide": int(empty.sum()), "trop_court": int(short.sum()),
              "plus_de_30s": int(long.sum())}
    return pairs[~(empty | short | long)].reset_index(drop=True), counts


def cut_talk(wav: Path, rows: pd.DataFrame, out_dir: Path):
    """Découpe un talk en FLAC. Renvoie (lignes écrites, nombre hors audio)."""
    audio, sr = sf.read(wav, dtype="int16", always_2d=False)
    if sr != SAMPLING_RATE or audio.ndim != 1:
        raise ValueError(f"{wav.name} : attendu mono {SAMPLING_RATE} Hz")
    out_dir.mkdir(parents=True, exist_ok=True)
    written, outside = [], 0
    for r in rows.itertuples():
        start, end = r.start_ms * sr // 1000, r.end_ms * sr // 1000
        if end > len(audio) + sr // 2:  # tolérance 0,5 s ; au-delà, mauvais audio
            outside += 1
            continue
        segment_id = f"{r.audio_filename}__{r.start_ms:08d}_{r.end_ms:08d}"
        path = out_dir / f"{segment_id}.flac"
        sf.write(path, audio[start:end], sr)
        written.append({"segment_id": segment_id, "talk_id": r.audio_filename,
                        "audio": path.relative_to(data_root()).as_posix(),
                        "transcription": r.transcription,
                        "translation": r.translation, "duration": r.duration})
    return written, outside


def check_no_leak(talks_by_split: dict) -> None:
    names = list(talks_by_split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = talks_by_split[a] & talks_by_split[b]
            assert not common, f"Fuite de données entre {a} et {b} : {sorted(common)}"


def prepare(cookies: str = None, download: bool = True, max_talks: int = None) -> dict:
    root = data_root()
    raw, audio_dir, manifests = root / "raw", root / "audio", root / "manifests"
    for d in (raw, audio_dir, manifests):
        d.mkdir(parents=True, exist_ok=True)
    if download:
        fetch_metadata(raw)
    urls = read_urls(raw / "TEDxTN_URLS.txt")

    pairs = {s: read_pairs(raw, p) for s, p in SPLITS.items()}
    check_no_leak({s: set(df["audio_filename"]) for s, (df, _) in pairs.items()})

    report = {}
    for split, (df, stats) in pairs.items():
        df, counts = filter_pairs(df)
        stats.update(counts, hors_audio=0, talks_manquants=[], segments_talks_manquants=0)
        talks = sorted(df["audio_filename"].unique())[:max_talks]
        rows = []
        for talk in talks:
            group = df[df["audio_filename"] == talk]
            wav = audio_dir / f"{talk}.wav"
            try:
                if download and not wav.exists():
                    wav = download_talk(talk, urls[talk], audio_dir, cookies)
                if not wav.exists():
                    raise FileNotFoundError(wav)
            except (KeyError, FileNotFoundError, subprocess.CalledProcessError) as e:
                print(f"[manquant] {talk} : {type(e).__name__}")
                stats["talks_manquants"].append(talk)
                stats["segments_talks_manquants"] += len(group)
                continue
            written, outside = cut_talk(wav, group, root / "segments" / split)
            rows += written
            stats["hors_audio"] += outside
        stats["segments_gardes"] = len(rows)
        with open(manifests / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        report[split] = stats
        print(split, {k: (len(v) if isinstance(v, list) else v) for k, v in stats.items()})
    (manifests / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
