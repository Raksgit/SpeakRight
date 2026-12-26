"""Prepare speechocean762 for training.

Usage (from the project root):
    python ml/prepare_dataset.py                # full run
    python ml/prepare_dataset.py --limit 50     # quick trial: 50 utterances per split

What it does:
  1. reads the raw parquet files (data/raw/speechocean762)
  2. splits the official training speakers into train / val (speaker-disjoint)
  3. converts every utterance into log-Mel features and caches them as .npy
  4. writes the labels and the run settings, so every experiment is reproducible

Outputs, in data/processed/:
    features/<utt_id>.npy   model input, shape (frames, 80)
    manifest.csv            one row per utterance: split, speaker, scores, file name
    annotations.jsonl       word- and phone-level labels (used in later milestones)
    run_config.json         feature settings, seed, validation speakers
    failed.txt              only if some utterances could not be processed
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "backend"))   # reuse backend/features.py

from features import LOGMEL_CONFIG, features_from_signal  # noqa: E402
from speechocean import (  # noqa: E402
    assign_split,
    clean_words,
    decode_audio,
    fraction_at_or_below,
    manifest_record,
    read_split,
    speaker_ages,
    split_speakers,
    summarize_manifest,
    utterance_id,
    word_accuracy_counts,
)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare speechocean762 for training.")
    parser.add_argument("--raw-dir", type=Path, default=BASE_DIR / "data" / "raw" / "speechocean762")
    parser.add_argument("--out-dir", type=Path, default=BASE_DIR / "data" / "processed")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="share of training speakers used for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N utterances of each split")
    parser.add_argument("--force", action="store_true",
                        help="recompute features that already exist")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------
def process_split(
    table: pd.DataFrame,
    official_split: str,
    val_speakers: set[str],
    features_dir: Path,
    force: bool,
) -> tuple[list[dict], list[dict], list[str]]:
    """Extract features for every utterance of one official split.

    Returns (manifest records, annotations, failure messages). A bad utterance
    is reported and skipped; it never stops the whole run.
    """
    config = LOGMEL_CONFIG
    records, annotations, failed = [], [], []

    for number, (_, row) in enumerate(
        tqdm(table.iterrows(), total=len(table), desc=official_split)
    ):
        utt_id = utterance_id(row["audio"], official_split, number)
        feature_file = features_dir / f"{utt_id}.npy"

        try:
            if feature_file.exists() and not force:
                n_frames = np.load(feature_file, mmap_mode="r").shape[0]
            else:
                features = features_from_signal(decode_audio(row["audio"]), config)
                np.save(feature_file, features)
                n_frames = features.shape[0]
        except Exception as error:
            failed.append(f"{utt_id}: {error}")
            continue

        duration = (n_frames - 1) * config.hop_length / config.sample_rate
        split = assign_split(official_split, str(row["speaker"]), val_speakers)

        records.append(manifest_record(row, utt_id, split, n_frames, feature_file.name, duration))
        annotations.append(
            {"utt_id": utt_id, "text": row["text"], "words": clean_words(row["words"])}
        )

    return records, annotations, failed


def print_word_report(counts: dict[int, int]) -> None:
    total = sum(counts.values())
    print("\nWord accuracy scores (train + val)")
    for score in range(11):
        share = 100 * counts[score] / total if total else 0.0
        print(f"  {score:>2}: {counts[score]:>6}  {share:5.1f}%")

    print("\nShare of words flagged as mispronounced if accuracy <= T:")
    for threshold in (5, 6, 7, 8, 9):
        print(f"  T={threshold}: {100 * fraction_at_or_below(counts, threshold):5.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = parse_args(argv)
    features_dir = args.out_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    print("Reading raw dataset...")
    tables = {name: read_split(args.raw_dir, name) for name in ("train", "test")}
    if args.limit:
        tables = {name: table.head(args.limit) for name, table in tables.items()}

    val_speakers = split_speakers(speaker_ages(tables["train"]), args.val_fraction, args.seed)
    print(f"Validation speakers: {len(val_speakers)} of {tables['train']['speaker'].nunique()} training speakers")

    records, annotations, failed = [], [], []
    for name, table in tables.items():
        split_records, split_annotations, split_failed = process_split(
            table, name, val_speakers, features_dir, args.force
        )
        records += split_records
        annotations += split_annotations
        failed += split_failed

    if not records:
        print("No utterances were processed. Check the raw data folder.")
        return 1

    manifest = pd.DataFrame(records)
    manifest.to_csv(args.out_dir / "manifest.csv", index=False)

    with (args.out_dir / "annotations.jsonl").open("w", encoding="utf-8") as file:
        for item in annotations:
            file.write(json.dumps(item) + "\n")

    run_config = {
        "feature_config": asdict(LOGMEL_CONFIG),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "limit": args.limit,
        "val_speakers": sorted(val_speakers),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if failed:
        (args.out_dir / "failed.txt").write_text("\n".join(failed), encoding="utf-8")

    print("\nSplit summary")
    print(summarize_manifest(manifest).to_string())

    train_val_ids = set(manifest.loc[manifest["split"].isin(["train", "val"]), "utt_id"])
    counts = word_accuracy_counts(a for a in annotations if a["utt_id"] in train_val_ids)
    print_word_report(counts)

    print(f"\nProcessed {len(records)} utterances, {len(failed)} failed.")
    print(f"Output: {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())