"""SpeakRight command-line prototype.

Flow: choose level -> read the paragraph aloud -> speech-to-text ->
align with the target -> red/green feedback -> retry wrong words.

Run from the project root:  python backend/main_cli.py
"""

from __future__ import annotations

from aligner import CORRECT, align, apply_retry, summarize
from audio_recorder import OUTPUT_FILE, record_audio
from paragraph import get_random_paragraph
from transcriber import get_model, transcribe

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
LEVELS = ("easy", "medium", "hard")
PARAGRAPH_SECONDS = 10   # time allowed to read the whole paragraph
RETRY_SECONDS = 3        # time allowed to say a single word

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


# ---------------------------------------------------------------------------
# Audio -> text
# ---------------------------------------------------------------------------
def listen(duration: int) -> str:
    """Record from the microphone and return what was said as plain text."""
    if record_audio(duration) is None:
        return ""

    print("Analyzing your speech...")
    words = transcribe(OUTPUT_FILE)
    return " ".join(word["word"] for word in words)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def colorize(item: dict) -> str:
    color = GREEN if item["status"] == CORRECT else RED
    return f"{color}{item['word']}{RESET}"


def show_paragraph(results: list[dict]) -> None:
    print("\n" + " ".join(colorize(item) for item in results))


def show_score(results: list[dict]) -> None:
    score = summarize(results)
    print(f"Score: {score['correct']}/{score['total']} words correct ({score['accuracy']}%)")


def show_wrong_words(results: list[dict]) -> None:
    print("\nWords to practise:")
    for item in results:
        if item["status"] != CORRECT:
            heard = item["heard"] or "(nothing)"
            print(f"  {item['index'] + 1:>2}. {item['word']:<14} heard: {heard}")


# ---------------------------------------------------------------------------
# User input
# ---------------------------------------------------------------------------
def choose_level() -> str:
    while True:
        level = input("Choose difficulty (easy / medium / hard): ").strip().lower()
        if level in LEVELS:
            return level
        print("Please type easy, medium, or hard.")


# ---------------------------------------------------------------------------
# Retry loop: wrong -> correct
# ---------------------------------------------------------------------------
def retry_loop(results: list[dict]) -> None:
    while True:
        if all(item["status"] == CORRECT for item in results):
            print("\nPerfect! Every word is green.")
            return

        show_wrong_words(results)
        choice = input("\nType a word number to retry it (or press Enter to finish): ").strip()

        if not choice:
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(results):
            print("Please enter one of the numbers listed above.")
            continue

        item = results[int(choice) - 1]
        if item["status"] == CORRECT:
            print(f"'{item['word']}' is already green.")
            continue

        input(f"Press Enter, then say just: {item['word']} ")
        heard_text = listen(RETRY_SECONDS)
        apply_retry(results, item["index"], heard_text)

        if item["status"] == CORRECT:
            print(f"Correct! '{item['word']}' is now green.")
        else:
            print(f"Not yet. I heard: {item['heard'] or '(nothing)'}. Try again.")

        show_paragraph(results)
        show_score(results)


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------
def main() -> None:
    print("\nWelcome to SpeakRight!")
    print("Loading speech model (first run can take a moment)...")
    get_model()  # load once now, so there is no long wait after recording

    level = choose_level()
    paragraph = get_random_paragraph(level)

    print("\nRead this aloud:\n")
    print(paragraph)
    input(f"\nPress Enter, then read it ({PARAGRAPH_SECONDS} seconds)... ")

    spoken_text = listen(PARAGRAPH_SECONDS)
    print(f"\nI heard: {spoken_text or '(nothing)'}")

    results = align(paragraph, spoken_text)
    show_paragraph(results)
    show_score(results)

    retry_loop(results)

    print("\nFinal result:")
    show_paragraph(results)
    show_score(results)


if __name__ == "__main__":
    main()