"""The prototype's toy numbers.

Default soft search uses weight 0.2 with normal length, which does not change the
toy rankings; the toy gain came from content-only length ("content" below), which
did worse on real benchmarks.
"""

import pytest

from deboil import Deboil, SoftBM25
from tests.data import toy_chinese, toy_portuguese

TOY_SETS = {"chinese": toy_chinese, "portuguese": toy_portuguese}

GOLDEN = [
    ("chinese", "plain", 2, 1.75),
    ("chinese", "soft", 2, 1.75),
    ("chinese", "content", 8, 1.00),
    ("portuguese", "plain", 0, 5.62),
    ("portuguese", "soft", 0, 5.00),
    ("portuguese", "content", 4, 3.75),
]


def ranks_of_targets(model, toy, mode):
    settings = {"plain": {"weight": 1.0}, "soft": {}, "content": {"length": "content"}}
    engine = SoftBM25(model, **settings[mode]).index(toy.sections)
    ranks = []
    for query, target in zip(toy.queries, toy.targets, strict=True):
        hits = engine.search(query, k=len(toy.sections))
        ranks.append([hit.position for hit in hits].index(target) + 1)
    return ranks


@pytest.mark.parametrize(("toy_name", "mode", "top_one", "mean_rank"), GOLDEN)
@pytest.mark.parametrize("protect", [["generic"], ["zh-standards", "pt-law"]])
def test_golden_numbers(toy_name, mode, top_one, mean_rank, protect):
    toy = TOY_SETS[toy_name]
    model = Deboil(max_flagged_share=None, protect=protect).fit(toy.sections)
    assert model.threshold == 8
    ranks = ranks_of_targets(model, toy, mode)
    assert sum(rank == 1 for rank in ranks) == top_one
    assert sum(ranks) / len(ranks) == pytest.approx(mean_rank, abs=0.005)


def test_soft_never_ranks_a_target_worse_on_chinese():
    model = Deboil(max_flagged_share=None).fit(toy_chinese.sections)
    plain = ranks_of_targets(model, toy_chinese, "plain")
    soft = ranks_of_targets(model, toy_chinese, "soft")
    assert all(s <= p for s, p in zip(soft, plain, strict=True))


def test_rules_are_left_alone():
    for toy, rules in [(toy_chinese, toy_chinese.rules), (toy_portuguese, [])]:
        model = Deboil(max_flagged_share=None).fit(toy.sections)
        masks = model.transform(rules)
        assert all(mask.boilerplate_share == 0 for mask in masks)
