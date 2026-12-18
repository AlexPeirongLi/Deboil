from deboil.protect import load_rulepack
from deboil.split import split_by_rules


def test_split_on_portuguese_articles():
    text = "Preâmbulo.\nArtigo 1.º\nObjeto.\n  Artigo 2.º\nDefinições.\n"
    rules = load_rulepack("pt-law").split
    assert split_by_rules(text, rules) == [
        "Preâmbulo.",
        "Artigo 1.º\nObjeto.",
        "Artigo 2.º\nDefinições.",
    ]


def test_split_on_chinese_articles():
    text = "第一条 为了规范管理。\n第二条 本办法适用于大坝。"
    rules = load_rulepack("zh-standards").split
    assert split_by_rules(text, rules) == ["第一条 为了规范管理。", "第二条 本办法适用于大坝。"]


def test_no_rules_keeps_text_whole():
    assert split_by_rules("  one section  ", ()) == ["one section"]
    assert split_by_rules("   ", ()) == []
