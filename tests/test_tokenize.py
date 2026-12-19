from deboil.tokenize import base_tokens, scoring_terms, term_flags


def texts(terms):
    return [term.text for term in terms]


def test_words_for_spaced_languages():
    assert texts(scoring_terms("a coima de 2000 euros")) == ["a", "coima", "de", "2000", "euros"]


def test_chinese_uses_overlapping_character_pairs():
    assert texts(scoring_terms("责令改正")) == ["责令", "令改", "改正"]


def test_punctuation_breaks_chinese_pairs():
    assert texts(scoring_terms("改正，罚款")) == ["改正", "罚款"]


def test_isolated_han_character_is_kept_as_single_token():
    assert texts(scoring_terms("按gb第6条")) == ["按", "gb", "第", "6", "条"]


def test_mixed_script_spans_point_into_text():
    text = "按gb 50010执行"
    for term in scoring_terms(text):
        assert text[term.start : term.end] == term.text


def test_base_tokens_split_han_into_characters():
    assert texts(base_tokens("改正 ok")) == ["改", "正", "ok"]


def test_word_needs_cover_threshold_share_of_hidden_characters():
    terms = scoring_terms("abcde")
    assert term_flags(terms, [True, True, True, True, False], 0.8) == [True]
    assert term_flags(terms, [True, True, True, False, False], 0.8) == [False]


def test_han_pair_needs_both_characters_hidden():
    terms = scoring_terms("改正罚")
    assert term_flags(terms, [True, True, False], 0.8) == [True, False]
