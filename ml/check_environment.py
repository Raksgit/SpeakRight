"""Check that the SpeakRight ML stack is installed and working.

Run from the project root:  python ml/check_environment.py

Prints library versions, the available hardware, and runs a tiny smoke test for
each key library. Exits with code 0 if everything required works, otherwise 1.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import sys

# import name -> pip package name
REQUIRED = {
    "numpy": "numpy",
    "librosa": "librosa",
    "torch": "torch",
    "torchaudio": "torchaudio",
    "jiwer": "jiwer",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
}
OPTIONAL = {
    "psutil": "psutil",
    "matplotlib": "matplotlib",
    "faster_whisper": "faster-whisper",
}


# ---------------------------------------------------------------------------
# Library checks
# ---------------------------------------------------------------------------
def check_import(module: str, package: str) -> tuple[bool, str]:
    """Return (ok, version-or-error-message) for one library."""
    try:
        importlib.import_module(module)
    except Exception as error:  # ImportError, or a broken native library
        return False, f"{type(error).__name__}: {error}"

    try:
        return True, importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return True, "unknown version"


def report_libraries(libraries: dict[str, str], label: str) -> dict[str, bool]:
    print(f"\n{label}")
    status = {}
    for module, package in libraries.items():
        ok, detail = check_import(module, package)
        status[module] = ok
        mark = "OK     " if ok else "MISSING"
        print(f"  [{mark}] {package:<16} {detail}")
    return status


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------
def describe_hardware(torch_ok: bool) -> None:
    print("\nHardware")
    print(f"  Python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    print(f"  CPU threads : {os.cpu_count()}")

    try:
        import psutil

        print(f"  RAM         : {psutil.virtual_memory().total / 1024**3:.1f} GB")
    except ImportError:
        print("  RAM         : (install psutil to show)")

    if not torch_ok:
        print("  GPU         : (torch not available, cannot check)")
        return

    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU         : {props.name}, {props.total_memory / 1024**3:.1f} GB")
    else:
        print("  GPU         : none detected -> training will run on CPU")


# ---------------------------------------------------------------------------
# Smoke tests (tiny real operations, not just imports)
# ---------------------------------------------------------------------------
def smoke_librosa() -> str:
    import librosa
    import numpy as np

    sample_rate = 16000
    t = np.linspace(0, 1, sample_rate, endpoint=False)
    signal = (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32")
    mel = librosa.feature.melspectrogram(y=signal, sr=sample_rate, n_mels=80)
    return f"log-Mel feature shape {librosa.power_to_db(mel).shape}"


def smoke_torch() -> str:
    import torch

    lstm = torch.nn.LSTM(input_size=80, hidden_size=32, batch_first=True, bidirectional=True)
    output, _ = lstm(torch.randn(2, 50, 80))
    return f"BiLSTM forward pass OK, output shape {tuple(output.shape)}"


def smoke_jiwer() -> str:
    import jiwer

    return f"WER('the cat sat', 'the cat sit') = {jiwer.wer('the cat sat', 'the cat sit'):.2f}"


SMOKE_TESTS = {"librosa": smoke_librosa, "torch": smoke_torch, "jiwer": smoke_jiwer}


def run_smoke_tests(status: dict[str, bool]) -> bool:
    print("\nSmoke tests")
    all_ok = True
    for module, test in SMOKE_TESTS.items():
        if not status.get(module):
            print(f"  [SKIP] {module}: not importable")
            all_ok = False
            continue
        try:
            print(f"  [PASS] {module}: {test()}")
        except Exception as error:
            print(f"  [FAIL] {module}: {type(error).__name__}: {error}")
            all_ok = False
    return all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    required = report_libraries(REQUIRED, "Required libraries")
    report_libraries(OPTIONAL, "Optional libraries")
    describe_hardware(torch_ok=required.get("torch", False))
    smoke_ok = run_smoke_tests(required)

    if all(required.values()) and smoke_ok:
        print("\nEnvironment ready.")
        return 0

    print("\nEnvironment NOT ready. Install with: pip install -r requirements-ml.txt")
    return 1


if __name__ == "__main__":
    sys.exit(main())