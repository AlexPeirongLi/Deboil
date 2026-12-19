from collections import Counter

import pytest

from deboil.detect import (
    auto_floor,
    cap_threshold,
    character_ngrams,
    choose_threshold,
    covered_characters,
    detect,
    document_frequency,
    peak_prominence,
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


def test_cap_keeps_a_threshold_that_flags_little():
    frequency = Counter({"a": 5, "b": 9})
    assert cap_threshold(frequency, 5, "auto: why", lambda runs: 0.1, 0.25) == (
        5,
        "auto: why",
        None,
    )


def test_cap_raises_the_threshold_to_the_smallest_safe_count():
    frequency = Counter({"a": 5, "b": 7, "c": 9, "d": 12})
    shares = {4: 0.9, 3: 0.6, 2: 0.3, 1: 0.2, 0: 0.0}
    threshold, reason, capped = cap_threshold(
        frequency, 5, "auto: why", lambda runs: shares[len(runs)], 0.25
    )
    assert threshold == 12
    assert capped == (5, 0.9, 0.2)
    assert reason.startswith("capped: why flagged 90% of tokens")
    assert reason.endswith("raised to 12 (20% flagged)")


def test_cap_can_turn_detection_off():
    threshold, _, capped = cap_threshold(Counter({"a": 5}), 5, "auto: x", lambda runs: 1.0, 0.25)
    assert threshold == 6
    assert capped == (5, 1.0, 0.0)


def test_detect_applies_the_cap_only_to_auto():
    texts = ["shared tail one", "shared tail two", "shared tail six", "other text"]
    always_high = lambda runs: 1.0 if runs else 0.0  # noqa: E731
    assert detect(texts, 6, 0.5, None, always_high, 0.25).capped is None
    capped = detect(texts * 3, 6, "auto", None, always_high, 0.25)
    assert capped.capped is not None
    assert capped.boilerplate == ()


def test_peak_prominence():
    sharp = Counter({3: 4, 8: 48})
    assert peak_prominence(sharp, 8, 3) == float("inf")
    smooth = Counter(dict.fromkeys(range(175, 260), 40))
    smooth[192] = 45
    assert peak_prominence(smooth, 192, 175) == pytest.approx(45 / 40)
    variants = Counter({100: 300, 101: 290, 102: 280, 140: 20})
    assert peak_prominence(variants, 100, 4) == 15


def test_gate_rejects_weak_peaks():
    runs = {f"run{index}": 8 for index in range(30)}
    runs.update({f"noise{index}": 5 for index in range(20)})
    frequency = Counter(runs)
    assert choose_threshold(frequency, 40, "auto", min_prominence=1.4)[0] == 8
    threshold, reason = choose_threshold(frequency, 40, "auto", min_prominence=2.0)
    assert threshold == 41
    assert reason.endswith("prominence 1.5, needs 2)")
    small = Counter({f"run{index}": 8 for index in range(5)})
    assert "fewer than 20 runs" in choose_threshold(small, 40, "auto", min_prominence=2.0)[1]
    at_floor = Counter({f"run{index}": 3 for index in range(50)})
    assert "fall away from the floor" in choose_threshold(at_floor, 40, "auto", min_prominence=2)[1]
