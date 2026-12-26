import numpy as np
import pytest
import soundfile as sf

from features import (
    LOGMEL_CONFIG,
    MFCC_CONFIG,
    FeatureConfig,
    FeatureExtractionError,
    extract_features,
    features_from_signal,
)

SAMPLE_RATE = 16000


def make_signal(seconds=1.0, sample_rate=SAMPLE_RATE, seed=0):
    """Two tones plus a little noise: a simple, repeatable test signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tones = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)
    noise = 0.02 * rng.standard_normal(t.size)
    return (tones + noise).astype("float32")


def expected_frames(signal, config=LOGMEL_CONFIG):
    return 1 + len(signal) // config.hop_length


# --- shapes -----------------------------------------------------------------
@pytest.mark.parametrize(
    "config, dim",
    [
        (LOGMEL_CONFIG, 80),
        (MFCC_CONFIG, 39),
        (FeatureConfig(use_deltas=True), 240),
        (FeatureConfig(kind="mfcc", use_deltas=False), 13),
    ],
)
def test_output_shape_matches_config(config, dim):
    signal = make_signal()
    features = features_from_signal(signal, config)

    assert features.shape == (expected_frames(signal, config), dim)
    assert config.feature_dim == dim


def test_output_is_float32_and_finite():
    features = features_from_signal(make_signal())
    assert features.dtype == np.float32
    assert np.all(np.isfinite(features))


def test_silence_gives_finite_features():
    features = features_from_signal(np.zeros(SAMPLE_RATE, dtype="float32"))
    assert np.all(np.isfinite(features))


# --- normalization ----------------------------------------------------------
def test_normalization_gives_zero_mean():
    features = features_from_signal(make_signal())
    assert np.allclose(features.mean(axis=0), 0, atol=1e-3)


def test_volume_does_not_change_normalized_features():
    loud = features_from_signal(make_signal())
    quiet = features_from_signal(make_signal() * 0.1)
    assert np.allclose(loud, quiet, atol=0.05)


# --- error handling ---------------------------------------------------------
def test_too_short_audio_is_rejected():
    with pytest.raises(FeatureExtractionError, match="too short"):
        features_from_signal(make_signal(seconds=0.1))


def test_empty_audio_is_rejected():
    with pytest.raises(FeatureExtractionError, match="empty"):
        features_from_signal(np.array([], dtype="float32"))


def test_nan_audio_is_rejected():
    bad = np.full(SAMPLE_RATE, np.nan, dtype="float32")
    with pytest.raises(FeatureExtractionError, match="NaN"):
        features_from_signal(bad)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FeatureExtractionError, match="not found"):
        extract_features(tmp_path / "does_not_exist.wav")


def test_invalid_kind_is_rejected():
    with pytest.raises(ValueError):
        FeatureConfig(kind="spectral")


# --- loading from files -----------------------------------------------------
def test_extract_features_from_wav_file(tmp_path):
    signal = make_signal()
    path = tmp_path / "tone.wav"
    sf.write(path, signal, SAMPLE_RATE)

    features = extract_features(path)

    assert features.shape == (expected_frames(signal), 80)


def test_audio_at_other_sample_rates_is_resampled(tmp_path):
    path = tmp_path / "tone_44k.wav"
    sf.write(path, make_signal(sample_rate=44100), 44100)

    features = extract_features(path)

    # 1 second of audio -> about 101 frames, whatever the original rate
    assert abs(features.shape[0] - 101) <= 2
    assert features.shape[1] == 80