import random

from hypothesis import given, settings
from hypothesis import strategies as st

from deboil import Deboil
from deboil.detect import character_ngrams, covered_characters
from deboil.mask import build_mask
from deboil.normalise import normalise
from deboil.protect import load_rulepacks

GENERIC = load_rulepacks(["generic"])

mixed_text = st.text(
    alphabet=st.one_of(
        st.characters(codec="utf-8", exclude_categories=("Cs",)),
        st.sampled_from("改正罚款 违反本办法 ,，。 ﬁ㎏Ｇé\u0301İ"),
    ),
    max_size=80,
)


@given(mixed_text)
def test_normalised_forms_share_one_offset_map(text):
    result = normalise(text)
    assert len(result.cased) == len(result.lowered) == len(result.starts) == len(result.ends)
    assert list(result.starts) == sorted(result.starts)
    for start, end in zip(result.starts, result.ends, strict=True):
        assert 0 <= start < end <= len(text)


@given(mixed_text, st.sets(st.text(min_size=6, max_size=6), max_size=5))
def test_mask_is_consistent(text, boilerplate):
    mask = build_mask(text, frozenset(boilerplate), 6, 0.8, GENERIC, ())
    assert len(mask.tokens) == len(mask.flags) == len(mask.spans)
    assert 0.0 <= mask.boilerplate_share <= 1.0
    for start, end in mask.spans + mask.protected_spans + mask.atomic_spans:
        assert 0 <= start < end <= len(text)
    assert build_mask(text, frozenset(boilerplate), 6, 0.8, GENERIC, ()) == mask


@given(st.text(alphabet="abc ", max_size=40), st.integers(min_value=2, max_value=6))
def test_every_covered_character_lies_in_a_boilerplate_run(text, length):
    boilerplate = set(list(character_ngrams(text, length))[:2])
    covered = covered_characters(text, boilerplate, length)
    for position, flag in enumerate(covered):
        windows = [
            text[start : start + length]
            for start in range(max(0, position - length + 1), position + 1)
            if start + length <= len(text)
        ]
        assert flag == any(window in boilerplate for window in windows)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.sampled_from(["alpha", "beta", "gamma", "delta", "epsilon"]), min_size=3))
def test_fit_does_not_depend_on_section_order(topics):
    sections = [
        f"the shared closing clause applies to {topic} {index}"
        for index, topic in enumerate(topics)
    ]
    sections += ["completely different words here", "nothing in common at all"] * 2
    shuffled = sections[:]
    random.Random(len(sections)).shuffle(shuffled)
    first = Deboil(max_flagged_share=None).fit(sections)
    second = Deboil(max_flagged_share=None).fit(shuffled)
    assert first.boilerplate == second.boilerplate
    assert first.threshold == second.threshold
