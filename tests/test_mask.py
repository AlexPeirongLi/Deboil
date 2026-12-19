import pytest

from deboil import Deboil
from deboil.mask import Mask, build_mask
from deboil.protect import RuleSet, load_rulepacks
from tests.data import toy_chinese

PENALTY_PROBE = (
    "违反本办法规定的，由县级以上人民政府有关主管部门责令限期改正，按GB 50010-2010第6.2.3条执行。"
)


def boilerplate_of(text, length=6):
    return frozenset(text[index : index + length] for index in range(len(text) - length + 1))


def test_protected_codes_stay_visible_and_boilerplate_goes():
    model = Deboil(max_flagged_share=None, protect=["zh-standards"]).fit(toy_chinese.sections)
    mask = model.transform([PENALTY_PROBE])[0]
    protected = [PENALTY_PROBE[start:end] for start, end in mask.protected_spans]
    assert protected == ["GB 50010-2010", "第6.2.3条"]
    assert mask.hard_text() == "按GB 50010-2010第6.2.3条执行。"


def test_rules_match_case_preserved_text():
    rules = load_rulepacks(["pt-law"])
    text = "nos termos do Decreto-Lei n.º 273/2003 e do decreto-lei n.º 1/99"
    mask = build_mask(text, frozenset(), 6, 0.8, rules, ())
    assert [text[start:end] for start, end in mask.protected_spans] == [
        "Decreto-Lei n.º 273/2003",
        "decreto-lei n.º 1/99",
    ]


def test_protect_beats_boilerplate():
    rules = load_rulepacks(["generic"])
    text = "apply ISO 9001:2015 now"
    mask = build_mask(text, boilerplate_of(text.lower()), 6, 0.8, rules, ())
    visible = [token for token, flag in zip(mask.tokens, mask.flags, strict=True) if not flag]
    assert visible == ["iso", "9001", "2015"]


def test_atomic_amount_is_hidden_only_as_a_whole():
    rules = load_rulepacks(["pt-law"])
    text = "coima de 2000 euros"
    partly = boilerplate_of("coima de 2000 eu")
    mask = build_mask(text, partly, 6, 0.8, rules, ())
    assert dict(zip(mask.tokens, mask.flags, strict=True)) == {
        "coima": True,
        "de": True,
        "2000": False,
        "euros": False,
    }
    whole = build_mask(text, boilerplate_of(text), 6, 0.8, rules, ())
    assert all(whole.flags)
    assert [text[start:end] for start, end in whole.atomic_spans] == ["2000 euros"]


def test_allow_phrases_are_never_hidden():
    text = "ordem de trabalhos aprovada"
    mask = build_mask(text, boilerplate_of(text), 6, 0.8, RuleSet(), ("Ordem de Trabalhos",))
    assert mask.flags == (False, False, False, True)


def test_share_and_empty_section():
    mask = build_mask("", frozenset(), 6, 0.8, RuleSet(), ())
    assert mask.tokens == ()
    assert mask.boilerplate_share == 0.0
    assert mask.hard_text() == ""


def test_spans_point_into_original_text():
    text = "Ｔｈｅ ＦＩＮＥ applies"
    mask = build_mask(text, frozenset(), 6, 0.8, RuleSet(), ())
    assert [text[start:end] for start, end in mask.spans] == ["Ｔｈｅ", "ＦＩＮＥ", "applies"]


def test_hard_text_cleans_leftover_punctuation():
    mask = Mask(
        original="Boiler, plate. Content here.",
        tokens=("boiler", "plate", "content", "here"),
        flags=(True, True, False, False),
        spans=((0, 6), (8, 13), (15, 22), (23, 27)),
        protected_spans=(),
        atomic_spans=(),
        boilerplate_share=0.5,
    )
    assert mask.hard_text() == "Content here."


def test_hard_text_keeps_text_without_boilerplate_intact():
    text = "First one. Second, third (x). End"
    assert build_mask(text, frozenset(), 6, 0.8, RuleSet(), ()).hard_text() == text


def test_hard_text_cuts_a_clause_with_its_sentence_end():
    text = "Keep this. Shared closing clause here. Keep that (too)."
    boilerplate = boilerplate_of("shared closing clause here")
    mask = build_mask(text, boilerplate, 6, 0.8, RuleSet(), ())
    assert mask.hard_text() == "Keep this. Keep that (too)."


def test_mask_is_frozen():
    mask = build_mask("text", frozenset(), 6, 0.8, RuleSet(), ())
    with pytest.raises(AttributeError):
        mask.tokens = ()  # type: ignore[misc]
