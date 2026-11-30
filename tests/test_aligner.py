from aligner import (
    CORRECT,
    WRONG,
    align,
    apply_retry,
    summarize,
    tokenize,
    verify_word,
)

TARGET = "The quick brown fox jumps over the lazy dog."


def statuses(results):
    return [item["status"] for item in results]


# --- tokenizing -------------------------------------------------------------
def test_tokenize_drops_punctuation_and_splits_hyphens():
    assert tokenize("The library's catalogue, sixth-century.") == [
        "The", "library's", "catalogue", "sixth", "century",
    ]


# --- alignment --------------------------------------------------------------
def test_perfect_reading_is_all_correct():
    spoken = "the quick brown fox jumps over the lazy dog"
    assert statuses(align(TARGET, spoken)) == [CORRECT] * 9


def test_substitution_and_omission():
    # "jumps" said as "jump", and the second "the" skipped
    spoken = "the quick brown fox jump over lazy dog"
    assert statuses(align(TARGET, spoken)) == [
        CORRECT, CORRECT, CORRECT, CORRECT,
        WRONG, CORRECT, WRONG, CORRECT, CORRECT,
    ]


def test_heard_records_substitution_and_omission():
    results = align(TARGET, "the quick brown fox jump over lazy dog")
    assert results[4]["heard"] == "jump"   # substituted
    assert results[6]["heard"] is None     # omitted


def test_extra_spoken_words_are_ignored():
    spoken = "the quick quick brown fox jumps over the lazy dog"
    assert statuses(align(TARGET, spoken)) == [CORRECT] * 9


def test_case_and_punctuation_do_not_matter():
    spoken = "THE quick, brown fox... jumps over the lazy dog!"
    assert statuses(align(TARGET, spoken)) == [CORRECT] * 9


def test_silence_marks_everything_wrong():
    assert statuses(align(TARGET, "")) == [WRONG] * 9


def test_unequal_replacement_pairs_in_order():
    results = align("I like green apples", "I like grain")
    assert statuses(results) == [CORRECT, CORRECT, WRONG, WRONG]
    assert results[2]["heard"] == "grain"
    assert results[3]["heard"] is None


def test_display_words_keep_original_case():
    results = align(TARGET, "")
    assert results[0]["word"] == "The"
    assert results[8]["word"] == "dog"


# --- summary ----------------------------------------------------------------
def test_summarize():
    results = align(TARGET, "the quick brown fox jump over lazy dog")
    assert summarize(results) == {"total": 9, "correct": 7, "accuracy": 78}


def test_summarize_empty():
    assert summarize([]) == {"total": 0, "correct": 0, "accuracy": 0}


# --- retry ------------------------------------------------------------------
def test_verify_word():
    assert verify_word("jumps", "Jumps.")
    assert verify_word("jumps", "uh jumps")
    assert not verify_word("jumps", "jump")


def test_retry_turns_wrong_into_correct():
    results = align(TARGET, "the quick brown fox jump over lazy dog")
    assert results[4]["status"] == WRONG

    apply_retry(results, 4, "jumps")

    assert results[4]["status"] == CORRECT
    assert results[4]["attempts"] == 1
    assert results[6]["status"] == WRONG   # other words untouched


def test_failed_retry_stays_wrong_and_counts_attempt():
    results = align(TARGET, "the quick brown fox jump over lazy dog")

    apply_retry(results, 4, "jump")

    assert results[4]["status"] == WRONG
    assert results[4]["attempts"] == 1