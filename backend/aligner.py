"""Align the user's spoken words with the target paragraph.

Pipeline:  tokenize -> normalize -> diff (SequenceMatcher) -> per-word status

The backend only says *what happened* to each word ("correct" or "wrong").
Choosing colors (green / red) is the frontend's job.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CORRECT = "correct"
WRONG = "wrong"

# A "word" is a run of letters and apostrophes.
# Hyphens and other punctuation split words: "sixth-century" -> sixth, century
_WORD_PATTERN = re.compile(r"[A-Za-z']+")


# ---------------------------------------------------------------------------
# Text preparation
# ---------------------------------------------------------------------------
def normalize(word: str) -> str:
    """Lowercase and strip stray apostrophes, so 'Dog' and 'dog' compare equal."""
    return word.lower().strip("'")


def tokenize(text: str) -> list[str]:
    """Split text into words, keeping the original case.

    Example: "The library's catalogue, sixth-century."
          -> ["The", "library's", "catalogue", "sixth", "century"]
    """
    text = text.replace("\u2019", "'")  # curly apostrophe -> straight
    return [word for word in _WORD_PATTERN.findall(text) if normalize(word)]


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------
def align(target_text: str, spoken_text: str) -> list[dict]:
    """Compare what the user said with the target paragraph.

    Returns one dict per TARGET word:
        index    position of the word in the paragraph
        word     the word as it should be displayed
        status   "correct" or "wrong"
        heard    what the speech model heard instead (None if omitted)
        attempts number of retries so far (starts at 0)
    """
    target_words = tokenize(target_text)
    target = [normalize(word) for word in target_words]
    spoken = [normalize(word) for word in tokenize(spoken_text)]

    results = [
        {"index": i, "word": word, "status": WRONG, "heard": None, "attempts": 0}
        for i, word in enumerate(target_words)
    ]

    matcher = SequenceMatcher(None, target, spoken, autojunk=False)

    for tag, t1, t2, s1, s2 in matcher.get_opcodes():
        if tag == "equal":
            # Same words on both sides -> read correctly.
            for i in range(t1, t2):
                results[i]["status"] = CORRECT
                results[i]["heard"] = spoken[s1 + (i - t1)]

        elif tag == "replace":
            # Different words in the same spot (substitution, e.g. jumps -> jump).
            # Pair them in order; target words with no partner were omitted.
            for offset, i in enumerate(range(t1, t2)):
                if s1 + offset < s2:
                    results[i]["heard"] = spoken[s1 + offset]

        # tag == "delete": word(s) skipped entirely -> stay WRONG, heard=None
        # tag == "insert": extra spoken words not in the target -> ignored

    return results


def summarize(results: list[dict]) -> dict:
    """Totals for the score display: {'total': 9, 'correct': 7, 'accuracy': 78}."""
    total = len(results)
    correct = sum(item["status"] == CORRECT for item in results)
    accuracy = round(100 * correct / total) if total else 0
    return {"total": total, "correct": correct, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------
def verify_word(target_word: str, retry_text: str) -> bool:
    """Did the user's retry contain the target word?

    Exact match only: accepting "jump" for "jumps" would defeat the purpose.
    Extra words in the retry are tolerated (microphone noise, "uh", etc.).
    """
    target = normalize(target_word)
    spoken = [normalize(word) for word in tokenize(retry_text)]
    return target in spoken


def apply_retry(results: list[dict], index: int, retry_text: str) -> dict:
    """Update ONE word after a retry. Wrong -> correct if verified."""
    item = results[index]
    item["attempts"] += 1

    if verify_word(item["word"], retry_text):
        item["status"] = CORRECT
        item["heard"] = normalize(item["word"])
    else:
        heard = tokenize(retry_text)
        item["heard"] = normalize(heard[0]) if heard else None

    return item