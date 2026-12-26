import io

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from speechocean import (
    assign_split,
    age_group,
    clean_words,
    decode_audio,
    find_parquet_files,
    fraction_at_or_below,
    load_manifest,
    manifest_record,
    speaker_ages,
    split_speakers,
    summarize_manifest,
    to_plain,
    utterance_id,
    word_accuracy_counts,
)


def make_ages(children=20, adults=20):
    ages = {f"c{i:02d}": 8 for i in range(children)}
    ages.update({f"a{i:02d}": 30 for i in range(adults)})
    return ages


def wav_bytes(sample_rate=16000, seconds=0.5):
    t = np.arange(int(sample_rate * seconds)) / sample_rate
    signal = (0.3 * np.sin(2 * np.pi * 300 * t)).astype("float32")
    buffer = io.BytesIO()
    sf.write(buffer, signal, sample_rate, format="WAV")
    return buffer.getvalue(), signal


# --- speaker split ----------------------------------------------------------
def test_split_is_deterministic():
    ages = make_ages()
    assert split_speakers(ages, 0.25, seed=1) == split_speakers(ages, 0.25, seed=1)


def test_different_seeds_give_different_splits():
    ages = make_ages()
    assert split_speakers(ages, 0.25, seed=1) != split_speakers(ages, 0.25, seed=2)


def test_split_is_stratified_by_age_group():
    chosen = split_speakers(make_ages(), 0.25, seed=0)
    assert sum(s.startswith("c") for s in chosen) == 5
    assert sum(s.startswith("a") for s in chosen) == 5


def test_split_only_returns_known_speakers():
    ages = make_ages()
    assert split_speakers(ages, 0.2) <= set(ages)


def test_zero_fraction_gives_no_validation_speakers():
    assert split_speakers(make_ages(), 0.0) == set()


@pytest.mark.parametrize("fraction", [-0.1, 1.0, 1.5])
def test_invalid_fraction_is_rejected(fraction):
    with pytest.raises(ValueError):
        split_speakers(make_ages(), fraction)


def test_assign_split_only_moves_training_rows():
    assert assign_split("train", "s1", {"s1"}) == "val"
    assert assign_split("train", "s2", {"s1"}) == "train"
    assert assign_split("test", "s1", {"s1"}) == "test"


def test_age_group_boundary():
    assert age_group(17) == "child"
    assert age_group(18) == "adult"


def test_speaker_ages_uses_one_age_per_speaker():
    table = pd.DataFrame({"speaker": ["0001", "0001", "0002"], "age": [7, 7, 31]})
    assert speaker_ages(table) == {"0001": 7, "0002": 31}


# --- cleaning ---------------------------------------------------------------
def test_to_plain_converts_numpy_types():
    value = {"a": np.array([1, 2]), "b": np.float64(1.5), "c": [np.int64(3)]}
    plain = to_plain(value)
    assert plain == {"a": [1, 2], "b": 1.5, "c": [3]}
    assert type(plain["b"]) is float
    assert type(plain["c"][0]) is int


def test_clean_words_renames_keys_and_converts_arrays():
    words = np.array(
        [
            {
                "text": "LISA",
                "accuracy": 5,
                "stress": 10,
                "total": 6,
                "phones": np.array(["L", "IY1", "S", "AH0"]),
                "phones-accuracy": np.array([0.4, 2.0, 2.0, 1.2]),
                "mispronunciations": np.array(
                    [{"canonical-phone": "L", "index": 0, "pronounced-phone": "D"}]
                ),
            }
        ],
        dtype=object,
    )

    cleaned = clean_words(words)

    assert cleaned[0]["phones"] == ["L", "IY1", "S", "AH0"]
    assert cleaned[0]["phones_accuracy"] == [0.4, 2.0, 2.0, 1.2]
    assert cleaned[0]["mispronunciations"] == [
        {"canonical_phone": "L", "index": 0, "pronounced_phone": "D"}
    ]


def test_clean_words_handles_missing_mispronunciations():
    word = {"text": "CAT", "accuracy": 10, "stress": 10, "total": 10,
            "phones": ["K"], "phones-accuracy": [2.0], "mispronunciations": None}
    assert clean_words([word])[0]["mispronunciations"] == []


def test_utterance_id_comes_from_audio_file_name():
    assert utterance_id({"path": "000030012.wav"}, "train", 0) == "000030012"


def test_utterance_id_falls_back_to_row_number():
    assert utterance_id({"path": None}, "test", 7) == "test_00007"


# --- audio decoding ---------------------------------------------------------
def test_decode_audio_roundtrip():
    data, original = wav_bytes()
    decoded = decode_audio({"bytes": data, "path": "x.wav"})

    assert decoded.dtype == np.float32
    assert decoded.shape == original.shape
    assert np.allclose(decoded, original, atol=1e-3)


def test_decode_audio_resamples_to_16k():
    data, original = wav_bytes(sample_rate=8000)
    decoded = decode_audio({"bytes": data, "path": "x.wav"})
    assert abs(len(decoded) - 2 * len(original)) <= 2


def test_decode_audio_without_bytes_is_rejected():
    with pytest.raises(ValueError, match="no embedded bytes"):
        decode_audio({"bytes": None, "path": "x.wav"})


# --- files and manifest -----------------------------------------------------
def test_find_parquet_files_searches_subfolders(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "train-00000-of-00002.parquet").touch()
    (tmp_path / "data" / "train-00001-of-00002.parquet").touch()
    (tmp_path / "data" / "test-00000-of-00001.parquet").touch()

    assert len(find_parquet_files(tmp_path, "train")) == 2
    assert len(find_parquet_files(tmp_path, "test")) == 1


def test_missing_dataset_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download the dataset"):
        find_parquet_files(tmp_path, "train")


def test_manifest_record_fields():
    row = {"speaker": "0003", "gender": "m", "age": 6, "text": "MARK IS GOING",
           "words": [{}, {}, {}], "accuracy": 9, "completeness": 10.0,
           "fluency": 9, "prosodic": 9, "total": 9}

    record = manifest_record(row, "000030012", "val", 301, "000030012.npy", 3.0)

    assert record["utt_id"] == "000030012"
    assert record["split"] == "val"
    assert record["age_group"] == "child"
    assert record["n_words"] == 3
    assert record["n_frames"] == 301
    assert record["accuracy"] == 9.0


def test_load_manifest_keeps_leading_zeros(tmp_path):
    path = tmp_path / "manifest.csv"
    pd.DataFrame({"utt_id": ["000030012"], "speaker": ["0003"], "n_frames": [301]}).to_csv(
        path, index=False
    )

    manifest = load_manifest(path)

    assert manifest.loc[0, "utt_id"] == "000030012"
    assert manifest.loc[0, "speaker"] == "0003"


def test_summarize_manifest_counts_per_split():
    manifest = pd.DataFrame(
        {
            "utt_id": ["a", "b", "c"],
            "split": ["train", "train", "test"],
            "speaker": ["s1", "s2", "s3"],
            "duration_s": [1800.0, 1800.0, 3600.0],
            "age_group": ["child", "adult", "child"],
            "accuracy": [8, 6, 7],
            "fluency": [9, 7, 8],
            "prosodic": [8, 6, 7],
            "total": [8, 6, 7],
        }
    )

    summary = summarize_manifest(manifest)

    assert list(summary.index) == ["train", "test"]
    assert summary.loc["train", "utterances"] == 2
    assert summary.loc["train", "hours"] == 1.0
    assert summary.loc["train", "child_share"] == 0.5
    assert summary.loc["test", "accuracy"] == 7.0


# --- word statistics --------------------------------------------------------
def test_word_accuracy_counts_and_fractions():
    annotations = [
        {"words": [{"accuracy": 10}, {"accuracy": 10}, {"accuracy": 4}]},
        {"words": [{"accuracy": 7}]},
    ]

    counts = word_accuracy_counts(annotations)

    assert counts[10] == 2 and counts[4] == 1 and counts[7] == 1
    assert fraction_at_or_below(counts, 6) == 0.25
    assert fraction_at_or_below(counts, 9) == 0.5
    assert fraction_at_or_below({s: 0 for s in range(11)}, 6) == 0.0