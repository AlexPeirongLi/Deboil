from collections import Counter

from deboil.detect import (
    auto_floor,
    character_ngrams,
    choose_threshold,
    covered_characters,
    detect,
    document_frequency,
    section_frequency,
)


def test_ngrams_are_distinct_runs():
    assert character_ngrams("aaaa", 2) == {"aa"}
    assert character_ngrams("abc", 4) == set()


def test_each_run_counts_once_per_section():
    frequency = section_frequency(["abab", "ab"], 2)
    assert frequency["ab"] == 2
    assert frequency["ba"] == 1


def test_each_run_counts_once_per_document():
    frequency = document_frequency(["ab", "ab", "ba"], ["one", "one", "two"], 2)
    assert frequency["ab"] == 1
    assert frequency["ba"] == 1


def test_detect_by_document_ignores_repeats_inside_one_document():
    texts = ["shared tail one", "shared tail two", "shared tail six", "other"]
    by_section = detect(texts, 6, 0.5)
    by_document = detect(texts, 6, 1.0, ["a", "a", "a", "b"])
    assert by_section.boilerplate
    assert by_document.threshold == 2
    assert "of 2 documents" in by_document.reason
    assert by_document.boilerplate == ()


def test_auto_floor_is_three_or_one_percent():
    assert auto_floor(10) == 3
    assert auto_floor(300) == 3
    assert auto_floor(1000) == 10
    assert auto_floor(1001) == 11


def test_auto_threshold_picks_most_common_count_above_floor():
    frequency = Counter({"a": 1, "b": 1, "c": 1, "d": 5, "e": 5, "f": 8})
    threshold, reason = choose_threshold(frequency, 10, "auto")
    assert threshold == 5
    assert "exactly 5 sections" in reason


def test_auto_threshold_ties_go_to_smaller_count():
    frequency = Counter({"a": 4, "b": 6})
    assert choose_threshold(frequency, 10, "auto")[0] == 4


def test_auto_threshold_finds_nothing_below_floor():
    threshold, reason = choose_threshold(Counter({"a": 2}), 10, "auto")
    assert threshold == 11
    assert "no run" in reason


def test_fixed_share_threshold():
    assert choose_threshold(Counter(), 40, 0.15)[0] == 6


def test_detect_returns_sorted_boilerplate():
    texts = ["shared tail one", "shared tail two", "shared tail six", "other"]
    detection = detect(texts, 6, 0.75)
    assert detection.threshold == 3
    assert detection.boilerplate == tuple(sorted(character_ngrams("shared tail ", 6)))


def test_covered_characters_marks_every_character_of_each_run():
    covered = covered_characters("xxabcdefyy", {"abcdef"}, 6)
    assert covered == [False, False, True, True, True, True, True, True, False, False]
