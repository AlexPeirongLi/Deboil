"""What each built-in pack keeps visible, on self-written sentences."""

import pytest

from deboil.mask import build_mask
from deboil.protect import load_rulepacks
from deboil.split import split_by_rules


def protected_text(pack, text):
    mask = build_mask(text, frozenset(), 6, 0.8, load_rulepacks([pack]), ())
    return [text[start:end] for start, end in mask.protected_spans]


def atomic_text(pack, text):
    mask = build_mask(text, frozenset(), 6, 0.8, load_rulepacks([pack]), ())
    return [text[start:end] for start, end in mask.atomic_spans]


@pytest.mark.parametrize(
    ("pack", "text", "expected"),
    [
        (
            "zh-law",
            "违反《建设工程质量管理条例》第二十八条第一款规定的，依照建质〔2020〕45号处理。",
            ["《建设工程质量管理条例》", "〔2020〕45号", "第二十八条第一款"],
        ),
        (
            "eu-law",
            "Under Article 83(5) of Regulation (EU) 2016/679 (OJ L 119, 4.5.2016, p. 1).",
            ["Article 83(5)", "OJ L 119, 4.5.2016, p. 1", "Regulation (EU) 2016/679"],
        ),
        (
            "en-contracts",
            "Subject to Section 9.2(b), the fees in Schedule 3 apply.",
            ["Section 9.2(b)", "Schedule 3"],
        ),
        (
            "finance",
            "See Note 7 of the Form 10-K, prepared under ASC 842.",
            ["ASC 842", "Form 10-K", "Note 7"],
        ),
    ],
)
def test_references_stay_visible(pack, text, expected):
    assert sorted(protected_text(pack, text)) == sorted(expected)


@pytest.mark.parametrize(
    ("pack", "text", "expected"),
    [
        ("zh-law", "应当在十五日内改正，自2026年12月18日起施行。", ["十五日内", "2026年12月18日"]),
        ("eu-law", "a fine of EUR 10 million from 25 May 2018", ["EUR 10 million", "25 May 2018"]),
        (
            "en-contracts",
            "within thirty (30) days after January 1, 2027",
            ["thirty (30) days", "January 1, 2027"],
        ),
        (
            "finance",
            "a loss of (1,234) in Q3 2026 on $1.2 billion",
            ["(1,234)", "Q3 2026", "$1.2 billion"],
        ),
    ],
)
def test_amounts_dates_and_periods_are_atomic(pack, text, expected):
    assert sorted(atomic_text(pack, text)) == sorted(expected)


@pytest.mark.parametrize(
    ("pack", "text", "count"),
    [
        ("zh-law", "第一章 总则\n第一条 为了规范管理。\n第二条 本条例适用于大坝。", 3),
        ("eu-law", "Recitals.\nArticle 1\nSubject matter.\nArticle 2\nScope.", 3),
        ("en-contracts", "1. Definitions\nTerms.\n2. Payment Terms\nFees.\nARTICLE III\nOther.", 3),
        ("finance", "Item 1. Business\nWe build dams.\nItem 1A. Risk Factors\nFloods.", 2),
    ],
)
def test_split_patterns(pack, text, count):
    assert len(split_by_rules(text, load_rulepacks([pack]).split)) == count
