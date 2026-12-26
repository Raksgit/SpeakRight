import io
import json

import numpy as np
import pandas as pd
import soundfile as sf

import prepare_dataset
from speechocean import load_manifest

SAMPLE_RATE = 16000


def wav_bytes(seed=0, seconds=0.6):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    signal = 0.2 * np.sin(2 * np.pi * 300 * t) + 0.02 * rng.standard_normal(t.size)
    buffer = io.BytesIO()
    sf.write(buffer, signal.astype("float32"), SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def make_row(speaker, age, number, audio_bytes=None):
    word = {"accuracy": 10, "phones": ["K", "AE1", "T"], "phones-accuracy": [2.0, 2.0, 2.0],
            "stress": 10, "text": "CAT", "total": 10, "mispronunciations": []}
    return {
        "accuracy": 8, "completeness": 1.0, "fluency": 9, "prosodic": 8, "total": 8,
        "text": "CAT SAT", "words": [word, dict(word, text="SAT", accuracy=6)],
        "speaker": speaker, "gender": "m", "age": age,
        "audio": {"bytes": audio_bytes or wav_bytes(seed=number),
                  "path": f"{speaker}{number:05d}.wav"},
    }


def make_table(speakers_and_ages, per_speaker=2, start=0):
    rows, number = [], start
    for speaker, age in speakers_and_ages:
        for _ in range(per_speaker):
            number += 1
            rows.append(make_row(speaker, age, number))
    return pd.DataFrame(rows)


def run(tmp_path, monkeypatch, tables):
    monkeypatch.setattr(prepare_dataset, "read_split", lambda raw_dir, split: tables[split].copy())
    return prepare_dataset.main(
        ["--raw-dir", str(tmp_path), "--out-dir", str(tmp_path / "out"), "--val-fraction", "0.2"]
    )


def default_tables():
    train_speakers = [(f"{i:04d}", 8) for i in range(1, 6)] + [(f"{i:04d}", 30) for i in range(6, 11)]
    test_speakers = [("0011", 9), ("0012", 28)]
    return {
        "train": make_table(train_speakers),
        "test": make_table(test_speakers, start=100),
    }


def test_end_to_end_small_dataset(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, default_tables()) == 0

    out = tmp_path / "out"
    manifest = load_manifest(out / "manifest.csv")

    # one row per utterance: 20 train-side + 4 test
    assert len(manifest) == 24
    assert (manifest["split"] == "test").sum() == 4
    # 10 training speakers, 20% -> one child and one adult speaker in validation
    assert manifest.loc[manifest["split"] == "val", "speaker"].nunique() == 2
    assert (manifest["split"] == "val").sum() == 4
    assert (manifest["split"] == "train").sum() == 16

    # no speaker appears in more than one split
    speakers = {name: set(group["speaker"]) for name, group in manifest.groupby("split")}
    assert not speakers["train"] & speakers["val"]
    assert not speakers["train"] & speakers["test"]
    assert not speakers["val"] & speakers["test"]

    # features exist, have the right shape, and match the manifest
    first = manifest.iloc[0]
    features = np.load(out / "features" / first["feature_file"])
    assert features.shape == (first["n_frames"], 80)

    # IDs keep their leading zeros after the CSV round trip
    assert first["utt_id"].startswith("0001")

    # annotations line up with the manifest
    lines = (out / "annotations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 24
    assert json.loads(lines[0])["words"][1]["text"] == "SAT"

    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert len(config["val_speakers"]) == 2


def test_second_run_gives_the_same_result(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, default_tables())
    first = load_manifest(tmp_path / "out" / "manifest.csv")

    run(tmp_path, monkeypatch, default_tables())
    second = load_manifest(tmp_path / "out" / "manifest.csv")

    assert first.equals(second)


def test_bad_audio_is_reported_and_skipped(tmp_path, monkeypatch):
    tables = default_tables()
    tables["train"].at[0, "audio"] = {"bytes": b"not audio", "path": "0001bad00.wav"}

    assert run(tmp_path, monkeypatch, tables) == 0

    out = tmp_path / "out"
    assert len(load_manifest(out / "manifest.csv")) == 23
    assert "0001bad00" in (out / "failed.txt").read_text(encoding="utf-8")