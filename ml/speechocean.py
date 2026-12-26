"""Helpers for loading and preparing the speechocean762 corpus.

Only pure functions live here (no command-line code), so they are easy to test.
The command-line script is ml/prepare_dataset.py.

Dataset facts (Hugging Face card, mispeech/speechocean762):
  * 2,500 train + 2,500 test utterances, 16 kHz, Mandarin-L1 speakers
  * sentence scores: accuracy, completeness, fluency, prosodic, total
  * word scores: accuracy (0-10), stress (5 or 10), total, plus phone scores (0-2)
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

TARGET_SAMPLE_RATE = 16000
CHILD_AGE_LIMIT = 18   # assumption: speakers younger than this are "child"
SENTENCE_LABELS = ("accuracy", "completeness", "fluency", "prosodic", "total")
SPLIT_ORDER = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Reading the raw data
# ---------------------------------------------------------------------------
def find_parquet_files(raw_dir: Path | str, split: str) -> list[Path]:
    """Find the parquet files of one official split, wherever they are under raw_dir."""
    files = sorted(Path(raw_dir).rglob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No '{split}-*.parquet' files found under {raw_dir}. "
            "Download the dataset first (see docs/architecture.md)."
        )
    return files


def read_split(raw_dir: Path | str, split: str) -> pd.DataFrame:
    """Read one official split ('train' or 'test') into a DataFrame."""
    files = find_parquet_files(raw_dir, split)
    try:
        frames = [pd.read_parquet(path) for path in files]
    except ImportError as error:
        raise RuntimeError("Reading parquet files needs pyarrow: pip install pyarrow") from error
    return pd.concat(frames, ignore_index=True)


def load_manifest(path: Path | str) -> pd.DataFrame:
    """Read manifest.csv. IDs must stay text, or '000030012' would lose its zeros."""
    return pd.read_csv(path, dtype={"utt_id": str, "speaker": str})


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def to_plain(value):
    """Convert numpy / pandas containers into plain Python types (JSON-safe)."""
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [to_plain(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def clean_words(words) -> list[dict]:
    """Plain-Python word annotations, with underscore key names."""
    cleaned = []
    for word in to_plain(words):
        mispronunciations = word.get("mispronunciations") or []
        cleaned.append(
            {
                "text": word["text"],
                "accuracy": word["accuracy"],
                "stress": word["stress"],
                "total": word["total"],
                "phones": word.get("phones", []),
                "phones_accuracy": word.get("phones-accuracy", []),
                "mispronunciations": [
                    {
                        "canonical_phone": item["canonical-phone"],
                        "index": item["index"],
                        "pronounced_phone": item["pronounced-phone"],
                    }
                    for item in mispronunciations
                ],
            }
        )
    return cleaned


def utterance_id(audio: dict, split: str, row_number: int) -> str:
    """Unique utterance ID: the audio file name without extension."""
    path = audio.get("path") if isinstance(audio, dict) else None
    return Path(path).stem if path else f"{split}_{row_number:05d}"


def decode_audio(audio: dict, target_sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Decode the audio bytes stored in the parquet file into a mono float32 signal."""
    data = audio.get("bytes") if isinstance(audio, dict) else None
    if not data:
        raise ValueError("Audio entry has no embedded bytes.")

    signal, sample_rate = sf.read(io.BytesIO(data), dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    if sample_rate != target_sample_rate:
        import librosa

        signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=target_sample_rate)

    return signal.astype("float32")


# ---------------------------------------------------------------------------
# Speaker-disjoint split
# ---------------------------------------------------------------------------
def age_group(age: int) -> str:
    return "child" if age < CHILD_AGE_LIMIT else "adult"


def speaker_ages(table: pd.DataFrame) -> dict[str, int]:
    """Map each speaker ID to their age."""
    first_rows = table.drop_duplicates("speaker")
    return {str(s): int(a) for s, a in zip(first_rows["speaker"], first_rows["age"])}


def split_speakers(
    ages: dict[str, int], val_fraction: float = 0.2, seed: int = 42
) -> set[str]:
    """Choose validation speakers, stratified by age group and fully deterministic.

    Every utterance of a chosen speaker goes to validation, so a speaker never
    appears in both training and validation (no speaker leakage).
    """
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be at least 0 and below 1.")

    rng = np.random.default_rng(seed)
    groups: dict[str, list[str]] = {}
    for speaker, age in sorted(ages.items()):
        groups.setdefault(age_group(age), []).append(speaker)

    validation: set[str] = set()
    for group in sorted(groups):
        members = groups[group]
        count = round(len(members) * val_fraction)
        if val_fraction > 0 and len(members) > 1:
            count = max(1, count)
        chosen = rng.permutation(len(members))[:count]
        validation.update(members[i] for i in chosen)
    return validation


def assign_split(official_split: str, speaker: str, val_speakers: set[str]) -> str:
    """Official 'train' rows of validation speakers become 'val'; 'test' stays 'test'."""
    if official_split == "train" and speaker in val_speakers:
        return "val"
    return official_split


# ---------------------------------------------------------------------------
# Manifest and statistics
# ---------------------------------------------------------------------------
def manifest_record(
    row, utt_id: str, split: str, n_frames: int, feature_file: str, duration: float
) -> dict:
    """One row of manifest.csv (utterance-level labels and file locations)."""
    age = int(row["age"])
    record = {
        "utt_id": utt_id,
        "split": split,
        "speaker": str(row["speaker"]),
        "gender": row["gender"],
        "age": age,
        "age_group": age_group(age),
        "text": row["text"],
        "n_words": len(row["words"]),
        "n_frames": int(n_frames),
        "duration_s": round(float(duration), 3),
        "feature_file": feature_file,
    }
    for label in SENTENCE_LABELS:
        record[label] = float(row[label])
    return record


def summarize_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Per-split overview: size, speakers, hours, mean scores, share of children."""
    summary = manifest.groupby("split").agg(
        utterances=("utt_id", "count"),
        speakers=("speaker", "nunique"),
        hours=("duration_s", "sum"),
        child_share=("age_group", lambda s: (s == "child").mean()),
        accuracy=("accuracy", "mean"),
        fluency=("fluency", "mean"),
        prosodic=("prosodic", "mean"),
        total=("total", "mean"),
    )
    summary["hours"] = summary["hours"] / 3600
    order = [name for name in SPLIT_ORDER if name in summary.index]
    return summary.loc[order].round(2)


def word_accuracy_counts(annotations) -> dict[int, int]:
    """How many words received each accuracy score (0-10)."""
    counts = {score: 0 for score in range(11)}
    for item in annotations:
        for word in item["words"]:
            score = int(word["accuracy"])
            if score in counts:
                counts[score] += 1
    return counts


def fraction_at_or_below(counts: dict[int, int], threshold: int) -> float:
    """Share of words whose accuracy score is <= threshold."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return sum(count for score, count in counts.items() if score <= threshold) / total