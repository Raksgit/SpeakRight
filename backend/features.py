"""Audio feature extraction for SpeakRight (Librosa).

Turns a waveform into a (frames, features) array, which is the input format of
the BiLSTM pronunciation model:

    audio file -> 16 kHz mono signal -> log-Mel (or MFCC) -> [deltas] -> normalize

Design choices (see docs/architecture.md):
  * 16 kHz mono          same as the recorder and Whisper
  * 25 ms window         one frame covers about one short speech sound
  * 10 ms hop            100 frames per second
  * 80 Mel bands         standard resolution for speech models
  * per-utterance CMVN   removes microphone gain and loudness differences
  * no silence trimming  pauses are a fluency signal, so they must be kept
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO = BASE_DIR / "data" / "recorded_audio.wav"

_VALID_KINDS = ("logmel", "mfcc")
_DELTA_WIDTH = 9          # frames used to estimate the derivative (must be odd)
_NORM_EPSILON = 1e-5      # avoids division by zero for constant features


class FeatureExtractionError(Exception):
    """Raised when audio cannot be turned into features."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """All feature settings in one place, so training and inference always match."""

    kind: str = "logmel"        # "logmel" or "mfcc"
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400       # 25 ms at 16 kHz
    hop_length: int = 160       # 10 ms at 16 kHz
    n_mels: int = 80
    n_mfcc: int = 13
    fmin: float = 20.0
    fmax: float = 8000.0
    use_deltas: bool = False    # add first and second derivatives (3x features)
    normalize: bool = True      # per-utterance mean/variance normalization
    min_duration: float = 0.2   # seconds; shorter audio is rejected

    def __post_init__(self) -> None:
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got '{self.kind}'.")
        if self.hop_length <= 0 or self.win_length > self.n_fft:
            raise ValueError("Need hop_length > 0 and win_length <= n_fft.")

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    @property
    def feature_dim(self) -> int:
        base = self.n_mels if self.kind == "logmel" else self.n_mfcc
        return base * 3 if self.use_deltas else base


LOGMEL_CONFIG = FeatureConfig()                                 # 80 features per frame
MFCC_CONFIG = FeatureConfig(kind="mfcc", use_deltas=True)       # 39 features per frame


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
def load_audio(path: Path | str, config: FeatureConfig = LOGMEL_CONFIG) -> np.ndarray:
    """Load an audio file as a mono float32 signal at the configured sample rate."""
    path = Path(path)
    if not path.is_file():
        raise FeatureExtractionError(f"Audio file not found: {path}")

    try:
        signal, _ = librosa.load(str(path), sr=config.sample_rate, mono=True)
    except Exception as error:
        raise FeatureExtractionError(f"Could not read audio '{path}': {error}") from error

    return signal


def check_signal(signal: np.ndarray, config: FeatureConfig) -> None:
    """Reject audio that cannot produce meaningful features."""
    if signal.ndim != 1:
        raise FeatureExtractionError("Audio must be a mono (1-D) signal.")
    if signal.size == 0:
        raise FeatureExtractionError("Audio is empty.")
    if not np.all(np.isfinite(signal)):
        raise FeatureExtractionError("Audio contains NaN or infinite values.")

    duration = signal.size / config.sample_rate
    if duration < config.min_duration:
        raise FeatureExtractionError(
            f"Audio is too short ({duration:.2f}s). Minimum is {config.min_duration}s."
        )


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------
def compute_log_mel(signal: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Log-Mel spectrogram in decibels, shape (n_mels, frames).

    Absolute dB scale (ref=1.0, no top_db clipping), so quiet and loud
    recordings differ only by a constant that normalization removes later.
    """
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    return librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)


def add_deltas(features: np.ndarray) -> np.ndarray:
    """Stack features with their first and second derivatives.

    Input (dims, frames) -> output (3 * dims, frames).
    """
    n_frames = features.shape[1]
    width = min(_DELTA_WIDTH, n_frames if n_frames % 2 == 1 else n_frames - 1)

    delta1 = librosa.feature.delta(features, width=width, order=1)
    delta2 = librosa.feature.delta(features, width=width, order=2)
    return np.concatenate([features, delta1, delta2], axis=0)


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Per-utterance mean/variance normalization (CMVN), shape (frames, dims)."""
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    return (features - mean) / (std + _NORM_EPSILON)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def features_from_signal(
    signal: np.ndarray, config: FeatureConfig = LOGMEL_CONFIG
) -> np.ndarray:
    """Convert a mono signal into model input of shape (frames, feature_dim), float32."""
    signal = np.asarray(signal, dtype=np.float32)
    check_signal(signal, config)

    features = compute_log_mel(signal, config)                    # (n_mels, frames)

    if config.kind == "mfcc":
        features = librosa.feature.mfcc(S=features, n_mfcc=config.n_mfcc)

    if config.use_deltas:
        features = add_deltas(features)

    features = features.T.astype(np.float32)                      # (frames, dims)

    if config.normalize:
        features = normalize_features(features)

    return features.astype(np.float32)


def extract_features(
    path: Path | str, config: FeatureConfig = LOGMEL_CONFIG
) -> np.ndarray:
    """Load an audio file and convert it into model input features."""
    return features_from_signal(load_audio(path, config), config)


# ---------------------------------------------------------------------------
# Command-line check
# ---------------------------------------------------------------------------
def main() -> None:
    audio_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_AUDIO
    print(f"Audio: {audio_path}\n")

    for name, config in (("log-Mel", LOGMEL_CONFIG), ("MFCC+deltas", MFCC_CONFIG)):
        try:
            features = extract_features(audio_path, config)
        except FeatureExtractionError as error:
            print(f"{name}: {error}")
            return

        seconds = features.shape[0] / config.frames_per_second
        print(
            f"{name:<12} shape={features.shape}  ~{seconds:.2f}s  "
            f"mean={features.mean():+.3f}  std={features.std():.3f}"
        )


if __name__ == "__main__":
    main()