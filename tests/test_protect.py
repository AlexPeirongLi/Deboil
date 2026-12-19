import textwrap

import pytest

from deboil import RulePackError, RulePackWarning
from deboil.protect import builtin_pack_names, load_rulepack, load_rulepacks, parse_rulepack


def write_pack(tmp_path, body, name="custom.yaml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return str(path)


def test_builtin_packs_include_generic():
    expected = {"generic", "zh-standards", "zh-law", "pt-law", "eu-law", "en-contracts", "finance"}
    assert expected <= set(builtin_pack_names())


@pytest.mark.parametrize("name", builtin_pack_names())
def test_every_builtin_pack_loads_without_warnings(name):
    pack = load_rulepack(name)
    assert pack.name == name
    assert pack.protect or pack.atomic


def test_split_and_allow_are_loaded(tmp_path):
    path = write_pack(
        tmp_path,
        """
        name: custom
        allow: ["ordem de trabalhos"]
        split:
          - name: heading
            pattern: '(?m)^Section \\d+'
        """,
    )
    pack = load_rulepack(path)
    assert pack.allow == ("ordem de trabalhos",)
    assert [rule.name for rule in pack.split] == ["heading"]
    assert load_rulepack("pt-law").split[0].name == "artigo"


def test_load_order_is_generic_then_builtin_then_files(tmp_path):
    path = write_pack(tmp_path, "name: mine\n")
    rules = load_rulepacks([path, "pt-law", "generic", "pt-law"])
    assert [pack.name for pack in rules.packs] == ["generic", "pt-law", "mine"]


def test_ruleset_combines_rules_in_load_order():
    rules = load_rulepacks(["zh-standards", "generic"])
    assert rules.protect[0].name == "section_sign"
    assert rules.split


def test_unknown_builtin_pack():
    with pytest.raises(RulePackError, match="unknown rule pack 'nope'"):
        load_rulepack("nope")


def test_missing_file():
    with pytest.raises(RulePackError, match="cannot read"):
        load_rulepack("missing/pack.yaml")


def test_example_that_does_not_match_fails(tmp_path):
    path = write_pack(
        tmp_path,
        """
        name: custom
        protect:
          - name: code
            pattern: 'AB\\d+'
            examples: ["AB12", "AC12"]
        """,
    )
    with pytest.raises(RulePackError, match="'AC12' does not match"):
        load_rulepack(path)


def test_pattern_that_does_not_compile_fails():
    data = {"name": "bad", "protect": [{"name": "x", "pattern": "(unclosed"}]}
    with pytest.raises(RulePackError, match="does not compile"):
        parse_rulepack(data, "test")


def test_pattern_matching_empty_string_fails():
    data = {"name": "bad", "atomic": [{"name": "x", "pattern": "\\d*"}]}
    with pytest.raises(RulePackError, match="empty string"):
        parse_rulepack(data, "test")


def test_should_match_test_must_be_found():
    data = {
        "name": "bad",
        "protect": [{"name": "code", "pattern": "AB\\d+"}],
        "tests": {"should_match": ["see CD12"]},
    }
    with pytest.raises(RulePackError, match="should match"):
        parse_rulepack(data, "test")


def test_should_match_accepts_atomic_rules():
    data = {
        "name": "ok",
        "atomic": [{"name": "date", "pattern": "\\d{4}-\\d{2}-\\d{2}"}],
        "tests": {"should_match": ["on 2026-01-01"]},
    }
    assert parse_rulepack(data, "test").atomic


def test_should_not_match_test_rejects_protect_match():
    data = {
        "name": "bad",
        "protect": [{"name": "number", "pattern": "[A-Z]{2}\\d+"}],
        "tests": {"should_not_match": ["code AB12 here"]},
    }
    with pytest.raises(RulePackError, match="must not match"):
        parse_rulepack(data, "test")


def test_unknown_keys_are_rejected():
    with pytest.raises(RulePackError, match="unknown keys"):
        parse_rulepack({"name": "x", "protekt": []}, "test")
    with pytest.raises(RulePackError, match="unknown keys"):
        parse_rulepack({"name": "x", "tests": {"should_mach": []}}, "test")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "must be a mapping"),
        ({}, "missing 'name'"),
        ({"name": "x", "version": "one"}, "'version' must be an integer"),
        ({"name": "x", "allow": "phrase"}, "'allow' must be a list"),
        ({"name": "x", "protect": {"a": 1}}, "must be a list of rules"),
        ({"name": "x", "protect": ["text"]}, "must be a mapping"),
        ({"name": "x", "protect": [{"name": "a"}]}, "needs a 'name' and a 'pattern'"),
        ({"name": "x", "tests": []}, "'tests' must be a mapping"),
    ],
)
def test_malformed_packs(data, message):
    with pytest.raises(RulePackError, match=message):
        parse_rulepack(data, "test")


def test_invalid_yaml(tmp_path):
    path = write_pack(tmp_path, "name: [unclosed\n")
    with pytest.raises(RulePackError, match="invalid YAML"):
        load_rulepack(path)


def test_protect_rule_that_matches_an_amount_warns():
    data = {"name": "risky", "protect": [{"name": "number", "pattern": "\\d+"}]}
    with pytest.warns(RulePackWarning, match="amounts belong in 'atomic'"):
        parse_rulepack(data, "test")


def test_atomic_amount_rule_does_not_warn():
    data = {"name": "fine", "atomic": [{"name": "number", "pattern": "\\d+ euros"}]}
    parse_rulepack(data, "test")
