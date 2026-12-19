from deboil.normalise import normalise


def test_lowercases_for_detection_and_keeps_case_for_rules():
    text = normalise("Decreto-Lei N.º 7")
    assert text.lowered == "decreto-lei n.o 7"
    assert text.cased == "Decreto-Lei N.o 7"


def test_nfkc_folds_full_width_characters():
    text = normalise("ＧＢ５００１０，")
    assert text.cased == "GB50010,"
    assert text.original_span(0, 2) == (0, 2)


def test_combining_marks_match_precomposed_characters():
    assert normalise("e\u0301").lowered == normalise("é").lowered


def test_offset_map_covers_whole_grapheme_cluster():
    text = normalise("ae\u0301b")
    start = text.lowered.index("é")
    assert text.original_span(start, start + 1) == (1, 3)


def test_expanding_characters_map_back_to_their_source():
    text = normalise("x㎏y")
    assert text.lowered == "xkgy"
    assert text.original_span(1, 3) == (1, 2)


def test_cased_and_lowered_have_equal_length_for_dotted_capital_i():
    text = normalise("İstanbul")
    assert len(text.cased) == len(text.lowered) == len(text.starts)


def test_original_span_rejects_empty_or_out_of_range_spans():
    import pytest

    text = normalise("abc")
    for start, end in [(1, 1), (0, 4), (-1, 2)]:
        with pytest.raises(ValueError, match="outside"):
            text.original_span(start, end)
